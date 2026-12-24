"""Tests for concurrent multipart/publication uploads and optional obstore bridge (#245)."""

from __future__ import annotations

import io
import json
import threading
import time
import types
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import pytest

from runplz import storage
from runplz.storage.errors import (
    StorageConfigError,
    StorageConflictError,
    StorageIntegrityError,
    StorageNotFoundError,
    StoragePermissionError,
    StorageTransientError,
    StorageUnsupportedError,
)
from runplz.storage.object_store import (
    GCSProvider,
    HttpResponse,
    S3CompatibleProvider,
    b2_profile,
    gcs_profile,
    r2_profile,
    s3_profile,
)
from runplz.storage.obstore_bridge import (
    map_obstore_error,
    obstore_available,
    resolve_storage_engine,
)
from runplz.storage.publication import OutputDestination, publish_outputs, resume_publication
from runplz.storage.types import StorageRef, compute_sha256_bytes


def test_s3_concurrent_multipart_upload_and_abort(tmp_path):
    lock = threading.Lock()
    active = 0
    peak_active = 0
    parts_received: dict[int, bytes] = {}
    completed_part_order: list[int] = []
    aborted = False
    fail_part_num: int | None = None

    def transport(method, url, headers, body, timeout):
        nonlocal active, peak_active, aborted
        parsed = urllib.parse.urlsplit(url)
        q = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
        if method == "POST" and "uploads" in q:
            return HttpResponse(
                200,
                {},
                b"<InitiateMultipartUploadResult><UploadId>up-conc-1</UploadId></InitiateMultipartUploadResult>",
            )
        if method == "PUT" and "partNumber" in q:
            pnum = int(q["partNumber"])
            with lock:
                active += 1
                peak_active = max(peak_active, active)
            try:
                time.sleep(0.02)
                if fail_part_num is not None and pnum == fail_part_num:
                    return HttpResponse(403, {}, b"AccessDenied")
                with lock:
                    parts_received[pnum] = body or b""
                return HttpResponse(200, {"ETag": f'"etag-{pnum}"'}, b"")
            finally:
                with lock:
                    active -= 1
        if method == "POST" and "uploadId" in q:
            root = ET.fromstring(body or b"")
            for el in root.findall("Part"):
                num_el = el.find("PartNumber")
                assert num_el is not None and num_el.text is not None
                completed_part_order.append(int(num_el.text))
            return HttpResponse(
                200,
                {"ETag": '"final-etag"'},
                b"<CompleteMultipartUploadResult><ETag>final-etag</ETag></CompleteMultipartUploadResult>",
            )
        if method == "DELETE" and "uploadId" in q:
            aborted = True
            return HttpResponse(204, {}, b"")
        raise AssertionError(f"Unexpected {method} {url}")

    provider = S3CompatibleProvider(
        transport=transport,
        multipart_threshold=100,
        multipart_part_size=40,
        multipart_max_concurrency=3,
    )
    prof = s3_profile("s3-conc", region="us-east-1", anonymous=True, max_concurrency=3)
    data = b"0123456789" * 24  # 240 bytes -> 6 parts of 40 bytes
    src = tmp_path / "payload.bin"
    src.write_bytes(data)

    ref = StorageRef(scheme="s3", location="bucket/big.bin", profile="s3-conc")
    info = provider.put(ref, src, profile=prof)
    assert info.size == len(data)
    assert info.etag == "final-etag"
    assert completed_part_order == [1, 2, 3, 4, 5, 6]
    assert b"".join(parts_received[i] for i in sorted(parts_received)) == data
    assert peak_active >= 2
    assert not aborted

    # Failure during concurrent upload must abort the multipart upload cleanly
    fail_part_num = 3
    with pytest.raises(StoragePermissionError):
        provider.put(ref, src, profile=prof)
    assert aborted is True

    # Invalid profile max_concurrency validation
    with pytest.raises(StorageConfigError):
        s3_profile("bad-conc", max_concurrency=0)
    with pytest.raises(StorageConfigError):
        s3_profile("bad-eng", engine="bogus")
    assert dict(
        r2_profile("r2-c", account_id="acct", engine="stdlib", max_concurrency=2).options
    ) == {
        "engine": "stdlib",
        "max_concurrency": "2",
    }
    assert dict(b2_profile("b2-c", region="us-west-004", max_concurrency=2).options) == {
        "max_concurrency": "2",
    }
    assert dict(gcs_profile("gs-c", engine="stdlib").options) == {"engine": "stdlib"}


def test_concurrent_publish_outputs_and_partial_failure(tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    for i in range(6):
        (out_dir / f"file_{i:02d}.txt").write_text(f"content-{i}", encoding="utf-8")

    dest_dir = tmp_path / "dest"
    dest = OutputDestination(name="archive", target=storage.ref(dest_dir, kind="prefix"))

    receipt = publish_outputs(out_dir, [dest], run_id="run-conc", attempt_id="att-1", max_workers=4)
    assert receipt.delivery_ok
    assert [f.path for f in receipt.destinations[0].files] == [
        f"file_{i:02d}.txt" for i in range(6)
    ]

    # Verify manifest preserves deterministic ordering
    manifest_path = dest_dir / "runs" / "run-conc" / "attempts" / "att-1" / ".runplz-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert [f["path"] for f in manifest["files"]] == [f"file_{i:02d}.txt" for i in range(6)]

    # Resume with max_workers=4 skips all verified files
    resumed = resume_publication(receipt, [dest], out_dir=out_dir, max_workers=4)
    assert resumed.delivery_ok

    # Partial failure during concurrent upload must NOT write manifest
    dest_fail = OutputDestination(
        name="flaky",
        target=storage.ref(tmp_path / "dest-fail", kind="prefix"),
    )
    from runplz.storage.local import LocalStorageProvider

    orig_put = LocalStorageProvider.put

    def flaky_put(self, ref, data, **kwargs):
        if ref.location.endswith("file_03.txt"):
            raise StorageTransientError("simulated failure")
        return orig_put(self, ref, data, **kwargs)

    with mock.patch.object(LocalStorageProvider, "put", flaky_put):
        fail_receipt = publish_outputs(
            out_dir, [dest_fail], run_id="run-fail", attempt_id="att-1", max_workers=3
        )
    assert not fail_receipt.delivery_ok
    st = fail_receipt.destinations[0]
    assert st.status in ("partial", "failed")
    assert st.manifest_uri is None

    with pytest.raises(StorageConfigError, match="max_workers"):
        publish_outputs(out_dir, [dest], max_workers=0)


# ---------------------------------------------------------------------------
# Offline fake obstore module tests
# ---------------------------------------------------------------------------


class _FakeNotFoundError(Exception):
    pass


class _FakePermissionDeniedError(Exception):
    pass


class _FakeAlreadyExistsError(Exception):
    pass


class _FakeNotSupportedError(Exception):
    pass


class _FakeGetResult:
    def __init__(self, data: bytes, meta: dict):
        self._data = data
        self.meta = meta

    def bytes(self) -> bytes:
        return self._data

    def stream(self, min_chunk_size: int = 1024):
        for i in range(0, len(self._data), max(1, min_chunk_size)):
            yield self._data[i : i + max(1, min_chunk_size)]


class _FakeObstoreBackend:
    def __init__(self, shared_objects: dict[str, tuple[bytes, dict]], **kwargs):
        self.init_kwargs = kwargs
        self._objects = shared_objects

    def head(self, key: str):
        if key not in self._objects:
            raise _FakeNotFoundError(f"{key} missing")
        return dict(self._objects[key][1])

    def list(self, *, prefix: str = "", offset: str | None = None):
        keys = sorted(k for k in self._objects if k.startswith(prefix))
        if offset:
            keys = [k for k in keys if k > offset]
        yield [dict(self._objects[k][1], path=k) for k in keys]

    def get(self, key: str, *, options: dict | None = None):
        if key not in self._objects:
            raise _FakeNotFoundError(f"{key} missing")
        data, meta = self._objects[key]
        if options and "range" in options and "offset" in options["range"]:
            data = data[options["range"]["offset"] :]
        return _FakeGetResult(data, meta)

    def get_range(self, key: str, *, start: int, length: int):
        if key not in self._objects:
            raise _FakeNotFoundError(f"{key} missing")
        return self._objects[key][0][start : start + length]

    def put(self, key: str, payload, *, mode="overwrite"):
        if mode == "create" and key in self._objects:
            raise _FakeAlreadyExistsError(f"{key} exists")
        if isinstance(mode, dict) and "update" in mode:
            expected_etag = mode["update"].get("e_tag")
            if key not in self._objects or self._objects[key][1].get("e_tag") != expected_etag:
                raise _FakeAlreadyExistsError("etag mismatch")
        if isinstance(payload, Path):
            raw = payload.read_bytes()
        elif isinstance(payload, (bytes, bytearray)):
            raw = bytes(payload)
        else:
            raw = payload.read()
        etag = f'"etag-{len(raw)}"'
        meta = {
            "path": key,
            "size": len(raw),
            "e_tag": etag,
            "version": "v1",
            "attributes": {"runplz-sha256": compute_sha256_bytes(raw)},
        }
        self._objects[key] = (raw, meta)
        return {"e_tag": etag, "version": "v1"}

    def delete(self, key: str):
        if key not in self._objects:
            raise _FakeNotFoundError(f"{key} missing")
        del self._objects[key]

    def copy(self, src: str, dst: str):
        if src not in self._objects:
            raise _FakeNotFoundError(f"{src} missing")
        data, meta = self._objects[src]
        self._objects[dst] = (data, dict(meta, path=dst))


def _make_fake_obstore():
    store_data: dict[str, tuple[bytes, dict]] = {}
    captured_inits: list[dict] = []

    class _S3Store(_FakeObstoreBackend):
        def __init__(self, **kwargs):
            captured_inits.append({"kind": "s3", **kwargs})
            super().__init__(store_data, **kwargs)

    class _GCSStore(_FakeObstoreBackend):
        def __init__(self, **kwargs):
            captured_inits.append({"kind": "gcs", **kwargs})
            super().__init__(store_data, **kwargs)

    store_ns = types.SimpleNamespace(S3Store=_S3Store, GCSStore=_GCSStore)
    return types.SimpleNamespace(store=store_ns), captured_inits


def test_obstore_engine_resolution_and_error_mapping():
    fake_mod, _ = _make_fake_obstore()
    assert obstore_available(fake_mod) is True

    # Custom transport stays on stdlib in auto mode
    assert (
        resolve_storage_engine(None, has_custom_transport=True, obstore_module=fake_mod) == "stdlib"
    )
    assert (
        resolve_storage_engine(None, has_custom_transport=False, obstore_module=fake_mod)
        == "obstore"
    )
    assert (
        resolve_storage_engine(
            s3_profile("p", engine="stdlib"), has_custom_transport=False, obstore_module=fake_mod
        )
        == "stdlib"
    )
    with mock.patch(
        "runplz.storage.obstore_bridge.importlib.import_module", side_effect=ImportError
    ):
        assert resolve_storage_engine(None, has_custom_transport=False) == "stdlib"
        with pytest.raises(StorageConfigError, match="pip install 'runplz\\[obstore\\]'"):
            resolve_storage_engine(s3_profile("p", engine="obstore"), has_custom_transport=False)

    # Error translation
    assert isinstance(
        map_obstore_error(_FakeNotFoundError("no"), uri="s3://b/k"), StorageNotFoundError
    )
    assert isinstance(
        map_obstore_error(_FakePermissionDeniedError("denied"), uri="s3://b/k"),
        StoragePermissionError,
    )
    assert isinstance(
        map_obstore_error(_FakeAlreadyExistsError("dup"), uri="s3://b/k"), StorageConflictError
    )
    assert isinstance(
        map_obstore_error(_FakeNotSupportedError("nope"), uri="s3://b/k"),
        StorageUnsupportedError,
    )
    assert isinstance(
        map_obstore_error(TimeoutError("slow"), uri="s3://b/k"), StorageTransientError
    )


def test_s3_and_gcs_obstore_runtime_delegation(tmp_path):
    fake_mod, inits = _make_fake_obstore()

    # S3 via obstore
    s3_prof = s3_profile(
        "s3-fast",
        region="us-west-2",
        endpoint="http://localhost:9000",
        addressing_style="path",
        anonymous=True,
        engine="obstore",
    )
    s3_prov = S3CompatibleProvider(obstore_module=fake_mod)
    ref_a = StorageRef(scheme="s3", location="bkt/dir/a.bin", profile="s3-fast")
    ref_b = StorageRef(scheme="s3", location="bkt/dir/b.bin", profile="s3-fast")

    payload = b"obstore-fast-path-data" * 10
    put_info = s3_prov.put(ref_a, payload, profile=s3_prof)
    assert put_info.size == len(payload)
    assert put_info.digest == compute_sha256_bytes(payload)
    assert inits[-1]["allow_http"] is True
    assert inits[-1]["virtual_hosted_style_request"] is False

    # Conditional create conflict
    with pytest.raises(StorageConflictError):
        s3_prov.put(ref_a, payload, overwrite=False, profile=s3_prof)

    # Stream upload via BytesIO + Path
    ref_io = StorageRef(scheme="s3", location="bkt/dir/io.bin", profile="s3-fast")
    s3_prov.put(ref_io, io.BytesIO(b"streamed"), profile=s3_prof)

    # Stat, range open_read, list pagination, materialize, copy
    st = s3_prov.stat(ref_a, profile=s3_prof)
    assert st.size == len(payload)
    assert s3_prov.open_read(ref_a, offset=2, length=5, profile=s3_prof).read() == payload[2:7]
    assert s3_prov.open_read(ref_a, offset=5, profile=s3_prof).read() == payload[5:]

    page1 = s3_prov.list(
        StorageRef(scheme="s3", location="bkt/dir/", profile="s3-fast", kind="prefix"),
        page_size=1,
        profile=s3_prof,
    )
    assert len(page1.entries) == 1
    assert page1.truncated is True
    page2 = s3_prov.list(
        StorageRef(scheme="s3", location="bkt/dir/", profile="s3-fast", kind="prefix"),
        token=page1.next_token,
        profile=s3_prof,
    )
    assert len(page2.entries) == 1

    dest_file = tmp_path / "downloaded.bin"
    mat = s3_prov.materialize(ref_a, dest_file, profile=s3_prof)
    assert mat.bytes_written == len(payload)
    assert dest_file.read_bytes() == payload

    # Digest mismatch raises StorageIntegrityError and leaves no partial file
    bad_ref = StorageRef(
        scheme="s3", location="bkt/dir/a.bin", profile="s3-fast", digest="sha256:" + "0" * 64
    )
    bad_dest = tmp_path / "bad.bin"
    with pytest.raises(StorageIntegrityError):
        s3_prov.materialize(bad_ref, bad_dest, profile=s3_prof)
    assert not bad_dest.exists()
    with pytest.raises(StorageIntegrityError):
        s3_prov.copy(bad_ref, ref_b, overwrite=True, src_profile=s3_prof, dst_profile=s3_prof)
    with pytest.raises(StorageNotFoundError):
        s3_prov.stat(ref_b, profile=s3_prof)

    # Conditional update via if_match + delete
    updated = s3_prov.put(
        ref_a, payload, overwrite=True, if_match=f'"{put_info.etag}"', profile=s3_prof
    )
    assert updated.size == len(payload)
    with pytest.raises(StorageConflictError):
        s3_prov.put(ref_a, payload, overwrite=True, if_match='"wrong-etag"', profile=s3_prof)

    copied = s3_prov.copy(ref_a, ref_b, overwrite=True, src_profile=s3_prof, dst_profile=s3_prof)
    assert copied.size == len(payload)

    # GCS via obstore (including custom endpoint + token)
    gcs_prof = gcs_profile(
        "gcs-fast",
        endpoint="http://localhost:4443",
        anonymous=False,
        engine="obstore",
    )
    gcs_prov = GCSProvider(obstore_module=fake_mod)
    gs_a = StorageRef(scheme="gs", location="gbkt/x.bin", profile="gcs-fast")
    gs_b = StorageRef(scheme="gs", location="gbkt/y.bin", profile="gcs-fast")
    src_file = tmp_path / "src.bin"
    src_file.write_bytes(b"gcs-obstore-bytes")
    with mock.patch.dict("os.environ", {"GCS_ACCESS_TOKEN": "tok-123"}, clear=False):
        g_info = gcs_prov.put(gs_a, src_file, profile=gcs_prof)
        assert g_info.size == len(b"gcs-obstore-bytes")
        assert gcs_prov.stat(gs_a, profile=gcs_prof).size == len(b"gcs-obstore-bytes")
        assert gcs_prov.open_read(gs_a, profile=gcs_prof).read() == b"gcs-obstore-bytes"
        assert (
            len(
                gcs_prov.list(
                    StorageRef(scheme="gs", location="gbkt/", profile="gcs-fast"), profile=gcs_prof
                ).entries
            )
            >= 1
        )
        assert gcs_prov.copy(
            gs_a, gs_b, overwrite=True, src_profile=gcs_prof, dst_profile=gcs_prof
        ).size == len(b"gcs-obstore-bytes")
        gs_mat = tmp_path / "gs_out.bin"
        assert gcs_prov.materialize(gs_a, gs_mat, profile=gcs_prof).bytes_written == len(
            b"gcs-obstore-bytes"
        )
        adapter = gcs_prov._maybe_obstore(gs_a, gcs_prof)
        assert adapter is not None
        adapter.delete(gs_b, "y.bin")
        with pytest.raises(StorageNotFoundError):
            gcs_prov.stat(gs_b, profile=gcs_prof)


def test_obstore_edge_cases_and_sequential_multipart(tmp_path):
    fake_mod, inits = _make_fake_obstore()

    # Invalid engine raises StorageConfigError
    with mock.patch.dict("os.environ", {"RUNPLZ_STORAGE_ENGINE": "invalid-eng"}, clear=False):
        with pytest.raises(StorageConfigError, match="Unsupported storage engine"):
            resolve_storage_engine(None, has_custom_transport=False, obstore_module=fake_mod)

    # map_obstore_error passthrough & unknown exception -> StorageTransientError
    existing = StorageNotFoundError("already mapped")
    assert map_obstore_error(existing, uri="s3://b/k") is existing
    assert isinstance(
        map_obstore_error(RuntimeError("boom"), uri="s3://b/k"), StorageTransientError
    )

    # S3 with static credentials + session token
    s3_prof = s3_profile("s3-creds", region="us-east-1", engine="obstore")
    s3_prov = S3CompatibleProvider(obstore_module=fake_mod)
    ref = StorageRef(scheme="s3", location="bkt/k.bin", profile="s3-creds")
    with mock.patch.dict(
        "os.environ",
        {
            "AWS_ACCESS_KEY_ID": "AKIA_TEST",
            "AWS_SECRET_ACCESS_KEY": "SECRET_TEST",
            "AWS_SESSION_TOKEN": "TOK_TEST",
        },
        clear=False,
    ):
        s3_prov.put(
            ref,
            io.StringIO("hello-text"),  # type: ignore[arg-type]
            expected_digest=compute_sha256_bytes(b"hello-text"),
            profile=s3_prof,
        )
        assert inits[-1]["access_key_id"] == "AKIA_TEST"
        assert inits[-1]["session_token"] == "TOK_TEST"

        # Stat version mismatch & open_bytes digest verification
        adapter = s3_prov._maybe_obstore(ref, s3_prof)
        assert adapter is not None
        with pytest.raises(StorageConflictError, match="Version mismatch"):
            adapter.stat(
                StorageRef(scheme="s3", location="bkt/k.bin", profile="s3-creds", version="v999"),
                "k.bin",
            )
        ref_with_digest = StorageRef(
            scheme="s3",
            location="bkt/k.bin",
            profile="s3-creds",
            digest=compute_sha256_bytes(b"hello-text"),
        )
        assert adapter.open_bytes(ref_with_digest, "k.bin") == b"hello-text"
        assert adapter.stat(ref_with_digest, "k.bin").size == len(b"hello-text")

        # Unsupported payload type & error propagation on list/open/delete/copy
        with pytest.raises(StorageConfigError, match="Unsupported upload payload"):
            adapter.put(ref, "k.bin", 12345)  # type: ignore[arg-type]
        with pytest.raises(StorageNotFoundError):
            adapter.open_bytes(ref, "missing.bin")
        with pytest.raises(StorageNotFoundError):
            adapter.delete(ref, "missing.bin")
        with pytest.raises(StorageNotFoundError):
            adapter.copy(ref, "missing.bin", ref, "dst.bin")

        # Non-streaming materialize fallback (resp without .stream) + materialize error
        orig_get = adapter.store.get

        class _BytesOnlyResult:
            meta = {"size": 10, "e_tag": '"e1"'}

            def bytes(self):
                return b"hello-text"

        adapter.store.get = lambda _k, **_kw: _BytesOnlyResult()
        out_f = tmp_path / "bytes_only.bin"
        assert adapter.materialize(ref, "k.bin", out_f).bytes_written == 10
        assert out_f.read_bytes() == b"hello-text"
        adapter.store.get = orig_get

        with pytest.raises(StorageNotFoundError):
            adapter.materialize(ref, "missing.bin", tmp_path / "nope.bin")

        # list error propagation
        def _boom_list(**_kw):
            raise _FakePermissionDeniedError("no list")

        adapter.store.list = _boom_list
        with pytest.raises(StoragePermissionError):
            adapter.list(ref, "")

    # build_*_obstore_adapter raises when obstore unavailable
    from runplz.storage.obstore_bridge import build_gcs_obstore_adapter, build_s3_obstore_adapter

    with mock.patch(
        "runplz.storage.obstore_bridge.importlib.import_module", side_effect=ImportError
    ):
        with pytest.raises(StorageConfigError):
            build_s3_obstore_adapter(
                ref,
                None,
                bucket="b",
                provider_name="s3",
                endpoint="",
                region="us-east-1",
                addressing_style="virtual",
                creds=None,
                anonymous=True,
            )
        with pytest.raises(StorageConfigError):
            build_gcs_obstore_adapter(
                ref,
                None,
                bucket="b",
                endpoint="",
                token=None,
                anonymous=True,
            )

    # Sequential multipart (max_concurrency=1) + invalid profile option value
    seen_parts: list[int] = []

    def seq_transport(method, url, headers, body, timeout):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query, keep_blank_values=True))
        if method == "POST" and "uploads" in q:
            return HttpResponse(200, {}, b"<Res><UploadId>seq-1</UploadId></Res>")
        if method == "PUT" and "partNumber" in q:
            seen_parts.append(int(q["partNumber"]))
            return HttpResponse(200, {"ETag": f'"e-{q["partNumber"]}"'}, b"")
        if method == "POST" and "uploadId" in q:
            return HttpResponse(200, {"ETag": '"seq-done"'}, b"")
        raise AssertionError(f"Unexpected {method} {url}")

    seq_prov = S3CompatibleProvider(
        transport=seq_transport,
        multipart_threshold=10,
        multipart_part_size=8,
        multipart_max_concurrency=1,
    )
    seq_prof = s3_profile("seq", anonymous=True, max_concurrency=1)
    assert seq_prov.put(ref, b"0123456789abcdef", profile=seq_prof).etag == "seq-done"
    assert seen_parts == [1, 2]

    bad_prof = storage.StorageProfile(
        name="bad",
        provider="s3",
        scheme="s3",
        anonymous=True,
        options=(("max_concurrency", "notint"),),
    )
    with pytest.raises(StorageConfigError, match="max_concurrency"):
        seq_prov._effective_concurrency(bad_prof)
    bad_prof2 = storage.StorageProfile(
        name="bad2", provider="s3", scheme="s3", anonymous=True, options=(("max_concurrency", "0"),)
    )
    with pytest.raises(StorageConfigError, match="max_concurrency"):
        seq_prov._effective_concurrency(bad_prof2)


def test_obstore_put_uses_verified_snapshot(tmp_path):
    from runplz.storage.obstore_bridge import ObstoreAdapter

    path = tmp_path / "source"
    path.write_bytes(b"old")
    uploaded = []

    def put(key, payload, **kwargs):
        path.write_bytes(b"new")
        uploaded.append(payload.read_bytes())
        return {}

    adapter = ObstoreAdapter(
        types.SimpleNamespace(put=put),
        scheme="s3",
        provider_name="s3",
        bucket="b",
        profile_name=None,
    )
    info = adapter.put(storage.ref("s3://b/k"), "k", path)
    assert uploaded == [b"old"] and info.digest == compute_sha256_bytes(uploaded[0])

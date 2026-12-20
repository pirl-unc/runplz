"""Synthetic GCS transport with generation conditions, checksums and injected failures."""

import base64
import hashlib
import json
import threading
import time
from concurrent.futures import CancelledError
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

from runplz import storage, telemetry
from runplz.storage import publication
from runplz.storage.errors import StorageError, StorageTransientError
from runplz.storage.object_store import GCSProvider, HttpResponse, gcs_profile
from runplz.storage.ranges import TransferBudget

REF = storage.ref("gs://bucket/private/data")
PROFILE = gcs_profile("anon", anonymous=True)
CHUNK = 256 * 1024


class Store:
    def __init__(self, mode="ok", delay=0.002):
        self.mode = mode
        self.delay = delay
        self.cancel = threading.Event()
        self.sessions = {}
        self.objects = {}
        self.actions = []
        self.peak = self.running = 0
        self.lock = threading.Lock()

    def __call__(self, method, url, headers, body, timeout):
        parsed = urlsplit(url)
        q = parse_qs(parsed.query)
        name = unquote(parsed.path.split("/o/")[-1])

        def reply(obj=None, status=200, **kw):
            return HttpResponse(status, kw, json.dumps(obj or {}).encode())

        self.actions.append(method)
        if method == "GET":
            if self.mode == "other":
                return reply(dict(metadata={"runplz-upload": "other"}))
            return reply(self.objects[name]) if name in self.objects else reply(status=404)
        if method == "DELETE":
            if url in self.sessions:
                return reply(status=204)
            assert q["ifGenerationMatch"] == q["generation"] == [self.objects[name]["generation"]]
            if self.mode == "cleanup":
                return reply(status=403)
            del self.objects[name]
            return reply(status=204)
        if method == "POST" and "uploadType" in q:
            if q["uploadType"] == ["media"]:
                self.actions.append("manifest")
                return reply(dict(generation="44"))
            with self.lock:
                idx = len(self.sessions) + 1
                uri = f"https://invalid/session/{idx}"
                meta = json.loads(body)["metadata"]
                self.sessions[uri] = dict(
                    name=q["name"][0],
                    hash=hashlib.md5(usedforsecurity=False),
                    metadata=meta,
                    id=str(idx),
                    size=0,
                )
            if "runplz-upload" in meta:
                assert q["ifGenerationMatch"] == ["0"]
            if self.mode in ("other", "exists"):
                return reply(status=412)
            return reply(location=uri)
        if method == "PUT":
            s = self.sessions[url]
            with self.lock:
                self.running += 1
                self.peak = max(self.peak, self.running)
            time.sleep(self.delay)
            with self.lock:
                self.running -= 1
            if self.mode == "stall":
                raise StorageTransientError("timeout")
            if self.mode == "cancel":
                self.cancel.set()
            if self.mode == "retry" and not s.get("retried"):
                s["retried"] = True
                return reply(status=503)
            total = int(headers["Content-Range"].split("/")[1])
            s["hash"].update(body)
            s["size"] += len(body)
            if s["size"] < total:
                end = 0 if self.mode == "short" else s["size"] - 1
                return reply(status=308, **{"range": f"bytes=0-{end}"})
            digest = base64.b64encode(s["hash"].digest()).decode()
            obj = dict(
                generation=s["id"],
                size=s["size"],
                metadata=s["metadata"],
                md5Hash="BAD" if self.mode == "bad" else digest,
            )
            self.objects[s["name"]] = obj
            if self.mode == "lost":
                raise StorageTransientError("lost response")
            return reply(obj)
        assert parsed.path.endswith("/compose")
        assert q["ifGenerationMatch"] == ["0"]
        payload = json.loads(body)
        self.actions.append("compose")
        sources = payload["sourceObjects"]
        offsets = [int(s["name"].split("-")[-1]) for s in sources]
        assert offsets == sorted(offsets)
        assert all(self.objects[s["name"]]["generation"] == s["generation"] for s in sources)
        if self.mode == "collision":
            return reply(status=412)
        if self.mode == "invalid":
            return reply()
        if self.mode == "malformed":
            return HttpResponse(200, {}, b"!")
        return reply(
            dict(size=sum(self.objects[s["name"]]["size"] for s in sources), generation="42")
        )


@pytest.fixture
def file(tmp_path):
    path = tmp_path / "test"
    path.write_bytes(b"abcd" * (CHUNK * 2 + 1))
    return path


def provider(store):
    return GCSProvider(
        transport=store,
        multipart_threshold=CHUNK,
        multipart_part_size=CHUNK,
        transfer_budget=TransferBudget(2, CHUNK * 2),
    )


@pytest.mark.parametrize(
    "mode",
    [
        "ok",
        "retry",
        "stall",
        "cancel",
        "bad",
        "short",
        "lost",
        "other",
        "exists",
        "collision",
        "invalid",
        "malformed",
        "cleanup",
    ],
)
def test_publication(file, mode):
    store = Store(mode)
    driver = provider(store)
    with telemetry.measure() as stats:

        def put():
            return driver.put(
                REF, file, profile=PROFILE, overwrite=False, composite_parts=4, cancel=store.cancel
            )

        if mode in ("ok", "retry"):
            info = put()
            assert info.version == "42" and info.size == file.stat().st_size
            assert stats.data["uploaded_bytes"] == info.size
            assert bool(stats.data["retries"]) == (mode == "retry")
            assert store.peak == 2
        else:
            with pytest.raises(CancelledError if mode == "cancel" else StorageError):
                put()
            if mode not in ("collision", "invalid", "malformed", "cleanup"):
                assert "compose" not in store.actions
    if mode != "cleanup":
        assert not store.objects
    assert store.peak <= 2 and store.actions.count("PUT") <= 36


def test_manifest_last(file, monkeypatch):
    store = Store()
    driver = provider(store)
    monkeypatch.setenv("RUNPLZ_GCS_COMPOSITE_PARTS", "4")
    monkeypatch.setattr(publication, "resolve_provider", lambda ref: (driver, PROFILE))
    dest = storage.output("gs://bucket/dest")
    receipt = publication.publish_outputs(file.parent, [dest])
    assert receipt.delivery_ok and store.actions[-1] == "manifest"
    assert receipt.progress["uploaded_bytes"] == file.stat().st_size
    assert receipt.progress["manifest_seconds"] > 0
    assert publication.PublicationReceipt.from_dict(receipt.to_dict()).progress == receipt.progress
    assert "private" not in str(receipt.progress)
    for invalid in ("1", "abc"):
        monkeypatch.setenv("RUNPLZ_GCS_COMPOSITE_PARTS", invalid)
        with pytest.raises(StorageError):
            driver.put(REF, file, profile=PROFILE)


def test_recheck_pinned_resume(file, monkeypatch):
    from runplz.storage.types import compute_sha256_file

    expected = compute_sha256_file(file)

    def transport(method, url, headers, body, timeout):
        if "alt=media" not in url:
            return HttpResponse(
                200,
                {},
                json.dumps(
                    {
                        "metadata": {"runplz-sha256": expected},
                        "size": file.stat().st_size,
                        "generation": "7",
                    }
                ).encode(),
            )
        assert "generation=7" in url and "Range" in headers
        data = file.read_bytes()
        if corrupted:
            data = b"!" + data[1:]
        return HttpResponse(206, {"content-range": f"bytes 0-{len(data) - 1}/{len(data)}"}, data)

    monkeypatch.setenv("RUNPLZ_GCS_COMPOSITE_PARTS", "4")
    monkeypatch.setattr(publication, "resolve_provider", lambda ref: (provider(transport), PROFILE))
    dest = storage.output("gs://bucket/target", conflict_policy="skip_verified")
    for corrupted in (False, True):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(publication, "_commit_manifest", lambda *args: {})
            if corrupted:
                patch.setattr(
                    GCSProvider,
                    "put",
                    lambda *a, **kw: (_ for _ in ()).throw(StorageError("collision")),
                )
            receipt = publication.publish_outputs(file.parent, [dest])
            assert receipt.delivery_ok != corrupted

"""Optional Apache Arrow ``obstore`` runtime bridge for S3/R2/B2 and GCS (#245).

``runplz`` core remains zero-dependency pure stdlib Python 3.10+. When the
optional ``runplz[obstore]`` extra is installed (or explicitly selected via
``engine="obstore"`` / ``RUNPLZ_STORAGE_ENGINE=obstore``), object-store
providers can delegate transfers to ``obstore`` for Rust-speed parallel
multipart uploads and streaming downloads while preserving identical
``runplz.storage`` types, digest verification, and error semantics.
"""

from __future__ import annotations

__all__ = [
    "VALID_STORAGE_ENGINES",
    "obstore_available",
    "resolve_storage_engine",
    "map_obstore_error",
    "ObstoreAdapter",
    "build_s3_obstore_adapter",
    "build_gcs_obstore_adapter",
]

import importlib
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

from runplz.storage.errors import (
    StorageConfigError,
    StorageConflictError,
    StorageError,
    StorageNotFoundError,
    StoragePermissionError,
    StorageTransientError,
    StorageUnsupportedError,
)
from runplz.storage.local import LocalStorageProvider, write_stream_atomic
from runplz.storage.types import (
    ListPage,
    MaterializeResult,
    ObjectInfo,
    StorageProfile,
    StorageRef,
    compute_sha256_bytes,
    redact_uri,
    verify_digest_value,
)

VALID_STORAGE_ENGINES = ("auto", "stdlib", "obstore")
_DIGEST_ATTR_KEY = "runplz-sha256"
_STREAM_CHUNK_BYTES = 256 * 1024


def _load_obstore(obstore_module: Any = None) -> Any:
    if obstore_module is not None:
        return obstore_module
    try:
        return importlib.import_module("obstore")
    except ImportError:
        return None


def obstore_available(obstore_module: Any = None) -> bool:
    """Return True when the optional ``obstore`` package is importable."""
    return _load_obstore(obstore_module) is not None


def resolve_storage_engine(
    profile: Optional[StorageProfile],
    *,
    has_custom_transport: bool,
    obstore_module: Any = None,
) -> str:
    """Choose between ``'stdlib'`` and ``'obstore'`` for a storage operation."""
    raw = None
    if profile is not None:
        raw = dict(profile.options).get("engine")
    if not raw:
        raw = os.environ.get("RUNPLZ_STORAGE_ENGINE")
    engine = (str(raw).strip().lower() if raw else "auto") or "auto"
    if engine not in VALID_STORAGE_ENGINES:
        raise StorageConfigError(
            f"Unsupported storage engine {engine!r}; expected one of {VALID_STORAGE_ENGINES}."
        )
    if engine == "stdlib":
        return "stdlib"
    if engine == "obstore":
        if not obstore_available(obstore_module):
            raise StorageConfigError(
                "Storage engine 'obstore' requested, but 'obstore' is not installed. "
                "Install with: pip install 'runplz[obstore]'"
            )
        return "obstore"
    # engine == "auto": never bypass injected custom HTTP transports/fakes.
    if has_custom_transport:
        return "stdlib"
    return "obstore" if obstore_available(obstore_module) else "stdlib"


def map_obstore_error(exc: BaseException, *, uri: str) -> StorageError:
    """Translate an ``obstore`` or OS exception into a typed :class:`StorageError`."""
    if isinstance(exc, StorageError):
        return exc
    cls_name = type(exc).__name__
    msg = f"{redact_uri(uri)}: {exc}"
    if isinstance(exc, FileNotFoundError) or "NotFound" in cls_name:
        return StorageNotFoundError(msg)
    if (
        isinstance(exc, PermissionError)
        or "PermissionDenied" in cls_name
        or "Unauthenticated" in cls_name
    ):
        return StoragePermissionError(msg)
    if "AlreadyExists" in cls_name or "Precondition" in cls_name:
        return StorageConflictError(msg)
    if "NotSupported" in cls_name:
        return StorageUnsupportedError(msg)
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return StorageTransientError(msg)
    return StorageTransientError(msg)


def _extract_attr_digest(meta: Any) -> Optional[str]:
    if not isinstance(meta, dict):
        return None
    attrs = meta.get("attributes")
    if isinstance(attrs, dict):
        for k, v in attrs.items():
            if str(k).lower() in (_DIGEST_ATTR_KEY, "x-amz-meta-runplz-sha256", "metadata"):
                if isinstance(v, str) and v.strip():
                    return v.strip()
    return None


def _meta_to_object_info(
    meta: dict[str, Any],
    *,
    scheme: str,
    provider_name: str,
    bucket: str,
    key: str,
    profile_name: Optional[str],
    fallback_digest: Optional[str] = None,
) -> ObjectInfo:
    size_val = meta.get("size")
    etag = meta.get("e_tag") or meta.get("etag")
    if isinstance(etag, str):
        etag = etag.strip('"') or None
    version = meta.get("version") or None
    modified = meta.get("last_modified")
    modified_str = (
        modified.isoformat()
        if hasattr(modified, "isoformat")
        else (str(modified) if modified is not None else None)
    )
    digest = _extract_attr_digest(meta) or fallback_digest
    location = f"{bucket}/{key}" if key else bucket
    return ObjectInfo(
        ref=StorageRef(
            scheme=scheme,
            location=location,
            provider=provider_name,
            profile=profile_name,
            kind="file",
            version=str(version) if version is not None else None,
            digest=digest,
        ),
        size=int(size_val) if size_val is not None else None,
        is_dir=False,
        version=str(version) if version is not None else None,
        digest=digest,
        etag=etag,
        modified_at=modified_str,
    )


class ObstoreAdapter:
    """Adapter translating ``runplz.storage`` calls onto an ``obstore`` Store."""

    def __init__(
        self,
        store: Any,
        *,
        scheme: str,
        provider_name: str,
        bucket: str,
        profile_name: Optional[str],
    ):
        self.store = store
        self.scheme = scheme
        self.provider_name = provider_name
        self.bucket = bucket
        self.profile_name = profile_name

    def stat(self, ref: StorageRef, key: str) -> ObjectInfo:
        try:
            meta = dict(self.store.head(key))
        except Exception as exc:
            raise map_obstore_error(exc, uri=ref.uri) from exc
        info = _meta_to_object_info(
            meta,
            scheme=self.scheme,
            provider_name=self.provider_name,
            bucket=self.bucket,
            key=key,
            profile_name=self.profile_name,
        )
        if ref.version is not None and info.version is not None and info.version != ref.version:
            raise StorageConflictError(
                f"Version mismatch for {ref.uri}: expected {ref.version!r}, got {info.version!r}."
            )
        if ref.digest is not None and info.digest is not None:
            verify_digest_value(ref.digest, info.digest, label=ref.uri)
        return info

    def list(
        self,
        ref: StorageRef,
        prefix: str,
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
    ) -> ListPage:
        entries: list[ObjectInfo] = []
        next_token: Optional[str] = None
        truncated = False
        try:
            stream = (
                self.store.list(prefix=prefix, offset=token)
                if token
                else self.store.list(prefix=prefix)
            )
            for batch in stream:
                for raw_meta in batch:
                    meta = dict(raw_meta)
                    key = str(meta.get("path") or "").lstrip("/")
                    if not key:
                        continue
                    if page_size is not None and len(entries) >= page_size:
                        truncated = True
                        return ListPage(
                            entries=tuple(entries),
                            next_token=next_token,
                            truncated=True,
                        )
                    entries.append(
                        _meta_to_object_info(
                            meta,
                            scheme=self.scheme,
                            provider_name=self.provider_name,
                            bucket=self.bucket,
                            key=key,
                            profile_name=self.profile_name,
                        )
                    )
                    next_token = key
        except Exception as exc:
            raise map_obstore_error(exc, uri=ref.uri) from exc
        return ListPage(entries=tuple(entries), next_token=None, truncated=truncated)

    def open_bytes(
        self,
        ref: StorageRef,
        key: str,
        *,
        offset: Optional[int] = None,
        length: Optional[int] = None,
    ) -> bytes:
        try:
            if offset is not None or length is not None:
                start = offset or 0
                if length is not None:
                    data = bytes(self.store.get_range(key, start=start, length=length))
                else:
                    resp = self.store.get(key, options={"range": {"offset": start}})
                    data = bytes(resp.bytes())
            else:
                resp = self.store.get(key)
                data = bytes(resp.bytes())
        except Exception as exc:
            raise map_obstore_error(exc, uri=ref.uri) from exc
        if offset is None and length is None and ref.digest is not None:
            verify_digest_value(ref.digest, compute_sha256_bytes(data), label=ref.uri)
        return data

    def materialize(
        self,
        ref: StorageRef,
        key: str,
        dest: Path,
        *,
        expected_digest: Optional[str] = None,
        overwrite: bool = False,
    ) -> MaterializeResult:
        try:
            resp = self.store.get(key)
            meta = dict(getattr(resp, "meta", {}) or {})
            stream = getattr(resp, "stream", None)
            chunks = (
                stream(min_chunk_size=_STREAM_CHUNK_BYTES) if callable(stream) else (resp.bytes(),)
            )
            staged, actual = write_stream_atomic(
                (bytes(chunk) for chunk in chunks),
                dest,
                overwrite=overwrite,
                expected_digest=expected_digest or ref.digest,
                expected_size=meta.get("size"),
                label=ref.uri,
            )
        except StorageError:
            raise
        except Exception as exc:
            raise map_obstore_error(exc, uri=ref.uri) from exc
        info = _meta_to_object_info(
            meta,
            scheme=self.scheme,
            provider_name=self.provider_name,
            bucket=self.bucket,
            key=key,
            profile_name=self.profile_name,
            fallback_digest=actual,
        )
        return MaterializeResult(
            ref=ref,
            local_path=dest,
            bytes_written=staged.st_size,
            digest=actual,
            version=info.version or ref.version,
            skipped=False,
        )

    def put(
        self,
        ref: StorageRef,
        key: str,
        data: Union[bytes, bytearray, Path, BinaryIO],
        *,
        overwrite: bool = True,
        if_match: Optional[str] = None,
        if_none_match: bool = False,
        expected_digest: Optional[str] = None,
    ) -> ObjectInfo:
        put_kwargs: dict[str, Any] = {}
        if if_match is not None:
            put_kwargs["mode"] = {"update": {"e_tag": if_match}}
        elif if_none_match or not overwrite:
            put_kwargs["mode"] = "create"
        else:
            put_kwargs["mode"] = "overwrite"

        with ExitStack() as resources:
            if isinstance(data, (bytes, bytearray)):
                payload: Any = bytes(data)
                actual_digest = compute_sha256_bytes(payload)
                total_size = len(payload)
                if expected_digest is not None:
                    verify_digest_value(expected_digest, actual_digest, label=ref.uri)
            elif isinstance(data, Path) or hasattr(data, "read"):
                # obstore reopens paths internally. Give it a private snapshot of
                # the exact bytes verified, even if the caller replaces the path.
                directory = resources.enter_context(tempfile.TemporaryDirectory())
                payload = Path(directory) / "payload"
                if isinstance(data, Path):
                    info = LocalStorageProvider().put(
                        StorageRef(scheme="file", location=str(payload)),
                        data,
                        expected_digest=expected_digest,
                    )
                    assert info.size is not None and info.digest is not None
                    total_size, actual_digest = info.size, info.digest
                else:

                    def chunks():
                        while block := data.read(_STREAM_CHUNK_BYTES):
                            yield block.encode() if isinstance(block, str) else block

                    staged, actual_digest = write_stream_atomic(
                        chunks(),
                        payload,
                        overwrite=False,
                        expected_digest=expected_digest,
                        label=ref.uri,
                    )
                    total_size = staged.st_size
            else:
                raise StorageConfigError(f"Unsupported upload payload type: {type(data).__name__}.")
            try:
                result = dict(self.store.put(key, payload, **put_kwargs) or {})
            except Exception as exc:
                raise map_obstore_error(exc, uri=ref.uri) from exc

        etag = result.get("e_tag") or result.get("etag")
        if isinstance(etag, str):
            etag = etag.strip('"') or None
        version = result.get("version") or None
        return ObjectInfo(
            ref=StorageRef(
                scheme=self.scheme,
                location=ref.location,
                provider=self.provider_name,
                profile=self.profile_name,
                kind="file",
                version=str(version) if version is not None else None,
                digest=actual_digest,
            ),
            size=total_size,
            is_dir=False,
            version=str(version) if version is not None else None,
            digest=actual_digest,
            etag=etag,
        )

    def delete(self, ref: StorageRef, key: str) -> None:
        try:
            self.store.delete(key)
        except Exception as exc:
            raise map_obstore_error(exc, uri=ref.uri) from exc

    def copy(self, src: StorageRef, src_key: str, dst: StorageRef, dst_key: str) -> ObjectInfo:
        try:
            self.store.copy(src_key, dst_key)
        except Exception as exc:
            raise map_obstore_error(exc, uri=dst.uri) from exc
        return self.stat(dst, dst_key)


def build_s3_obstore_adapter(
    ref: StorageRef,
    profile: Optional[StorageProfile],
    *,
    bucket: str,
    provider_name: str,
    endpoint: str,
    region: str,
    addressing_style: str,
    creds: Optional[tuple[str, str, Optional[str]]],
    anonymous: bool,
    obstore_module: Any = None,
) -> ObstoreAdapter:
    """Build an :class:`ObstoreAdapter` backed by ``obstore.store.S3Store``."""
    mod = _load_obstore(obstore_module)
    if mod is None:
        raise StorageConfigError("obstore is not installed.")
    store_cls = mod.store.S3Store
    kwargs: dict[str, Any] = {
        "bucket": bucket,
        "region": region,
        "skip_signature": bool(anonymous),
        "virtual_hosted_style_request": addressing_style == "virtual",
    }
    if endpoint:
        kwargs["endpoint"] = endpoint
        if endpoint.startswith("http://"):
            kwargs["allow_http"] = True
    if creds is not None and not anonymous:
        access_key, secret_key, session_token = creds
        kwargs["access_key_id"] = access_key
        kwargs["secret_access_key"] = secret_key
        if session_token:
            kwargs["session_token"] = session_token
    store = store_cls(**kwargs)
    return ObstoreAdapter(
        store,
        scheme=ref.scheme,
        provider_name=provider_name,
        bucket=bucket,
        profile_name=ref.profile,
    )


def build_gcs_obstore_adapter(
    ref: StorageRef,
    profile: Optional[StorageProfile],
    *,
    bucket: str,
    endpoint: str,
    token: Optional[str],
    anonymous: bool,
    obstore_module: Any = None,
) -> ObstoreAdapter:
    """Build an :class:`ObstoreAdapter` backed by ``obstore.store.GCSStore``."""
    mod = _load_obstore(obstore_module)
    if mod is None:
        raise StorageConfigError("obstore is not installed.")
    store_cls = mod.store.GCSStore
    kwargs: dict[str, Any] = {
        "bucket": bucket,
        "skip_signature": bool(anonymous),
    }
    if endpoint and endpoint != "https://storage.googleapis.com":
        kwargs["url"] = endpoint
    if token and not anonymous:
        kwargs["token"] = token
    store = store_cls(**kwargs)
    return ObstoreAdapter(
        store,
        scheme="gs",
        provider_name="gcs",
        bucket=bucket,
        profile_name=ref.profile,
    )

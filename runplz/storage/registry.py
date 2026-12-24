"""Provider and named-profile registry for ``runplz.storage``.

Resolves both :class:`StorageRef` and :class:`VolumeSpec` through one central,
thread-safe registry so unknown schemes and ambiguous or unregistered profiles
fail before any I/O or compute provisioning.
"""

__all__ = [
    "NativeVolumeProvider",
    "register_provider",
    "unregister_provider",
    "list_providers",
    "register_profile",
    "unregister_profile",
    "get_profile",
    "list_profiles",
    "resolve_provider",
    "parse_ref",
]

import threading
import urllib.parse
from pathlib import Path
from typing import BinaryIO, Optional, Union

from runplz.storage.errors import StorageConfigError, StorageUnsupportedError
from runplz.storage.types import (
    ListPage,
    MaterializeResult,
    ObjectInfo,
    ProviderCapabilities,
    StorageProfile,
    StorageProvider,
    StorageRef,
    reject_secrets_in_uri,
)

_LOCK = threading.RLock()
_PROVIDERS_BY_NAME: dict[str, StorageProvider] = {}
_PROVIDERS_BY_SCHEME: dict[str, StorageProvider] = {}
_PROFILES: dict[str, StorageProfile] = {}


class NativeVolumeProvider(StorageProvider):
    """Provider representing named native volumes (e.g. ``modal://vol``, ``volume://vol``).

    Native volumes support mounting even when they expose no general-purpose
    direct file API outside the compute backend.
    """

    def __init__(self, name: str, schemes: tuple[str, ...]):
        self.name = name
        self.schemes = schemes

    def capabilities(self, profile: Optional[StorageProfile] = None) -> ProviderCapabilities:
        return ProviderCapabilities(
            read=False,
            write=False,
            stat=False,
            list=False,
            range_read=False,
            mount=True,
            remote_copy=False,
            conditional_write=False,
            resume=False,
            versioning=False,
            checksums=(),
        )

    def _unsupported(self, op: str) -> StorageUnsupportedError:
        return StorageUnsupportedError(
            f"Named volume provider {self.name!r} supports mounting only, not direct {op}()."
        )

    def stat(self, ref: StorageRef, *, profile: Optional[StorageProfile] = None) -> ObjectInfo:
        raise self._unsupported("stat")

    def list(
        self,
        ref: StorageRef,
        *,
        page_size: Optional[int] = None,
        token: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ListPage:
        raise self._unsupported("list")

    def open_read(
        self,
        ref: StorageRef,
        *,
        offset: int = 0,
        length: Optional[int] = None,
        profile: Optional[StorageProfile] = None,
    ) -> BinaryIO:
        raise self._unsupported("open")

    def materialize(
        self,
        ref: StorageRef,
        dest: Path,
        *,
        overwrite: bool = False,
        verify_digest: bool = True,
        profile: Optional[StorageProfile] = None,
    ) -> MaterializeResult:
        raise self._unsupported("materialize")

    def put(
        self,
        ref: StorageRef,
        data: Union[bytes, bytearray, Path, BinaryIO],
        *,
        overwrite: bool = True,
        if_match: Optional[str] = None,
        if_none_match: bool = False,
        expected_digest: Optional[str] = None,
        profile: Optional[StorageProfile] = None,
    ) -> ObjectInfo:
        raise self._unsupported("put")


def register_provider(provider: StorageProvider, *, replace: bool = False) -> None:
    """Register a :class:`StorageProvider` for its declared schemes."""
    if not isinstance(provider, StorageProvider):
        raise StorageConfigError("provider must be a StorageProvider instance.")
    if not provider.name or not provider.schemes:
        raise StorageConfigError("StorageProvider must define non-empty name and schemes.")
    with _LOCK:
        if not replace:
            if provider.name in _PROVIDERS_BY_NAME:
                raise StorageConfigError(
                    f"Storage provider {provider.name!r} is already registered."
                )
            for scheme in provider.schemes:
                if scheme in _PROVIDERS_BY_SCHEME:
                    raise StorageConfigError(
                        f"Storage scheme {scheme!r} is already registered by "
                        f"{_PROVIDERS_BY_SCHEME[scheme].name!r}."
                    )
        _PROVIDERS_BY_NAME[provider.name] = provider
        for scheme in provider.schemes:
            _PROVIDERS_BY_SCHEME[scheme.lower()] = provider


def unregister_provider(name: str) -> None:
    """Remove a registered provider by name (primarily for test teardown)."""
    with _LOCK:
        prov = _PROVIDERS_BY_NAME.pop(name, None)
        if prov is None:
            return
        for scheme in list(_PROVIDERS_BY_SCHEME):
            if _PROVIDERS_BY_SCHEME[scheme] is prov:
                del _PROVIDERS_BY_SCHEME[scheme]


def list_providers() -> tuple[str, ...]:
    with _LOCK:
        return tuple(sorted(_PROVIDERS_BY_NAME))


def register_profile(profile: StorageProfile, *, replace: bool = False) -> None:
    """Register a named :class:`StorageProfile`."""
    if not isinstance(profile, StorageProfile):
        raise StorageConfigError("profile must be a StorageProfile instance.")
    with _LOCK:
        if not replace and profile.name in _PROFILES:
            raise StorageConfigError(
                f"Storage profile {profile.name!r} is already registered; "
                "pass replace=True to update it."
            )
        _PROFILES[profile.name] = profile


def unregister_profile(name: str) -> None:
    with _LOCK:
        _PROFILES.pop(name, None)


def get_profile(name: str) -> StorageProfile:
    with _LOCK:
        try:
            return _PROFILES[name]
        except KeyError:
            known = ", ".join(sorted(_PROFILES)) or "(none)"
            raise StorageConfigError(
                f"Unknown storage profile {name!r}. Registered profiles: {known}."
            ) from None


def list_profiles() -> tuple[str, ...]:
    with _LOCK:
        return tuple(sorted(_PROFILES))


def resolve_provider(ref: StorageRef) -> tuple[StorageProvider, Optional[StorageProfile]]:
    """Resolve ``(provider, profile)`` for ``ref`` before any I/O occurs."""
    with _LOCK:
        profile: Optional[StorageProfile] = None
        if ref.profile is not None:
            profile = get_profile(ref.profile)
            if profile.scheme != ref.scheme:
                raise StorageConfigError(
                    f"Storage profile {profile.name!r} is configured for scheme "
                    f"{profile.scheme!r}, not {ref.scheme!r}."
                )
            prov = _PROVIDERS_BY_NAME.get(profile.provider) or _PROVIDERS_BY_SCHEME.get(
                profile.scheme
            )
            if prov is None:
                raise StorageConfigError(
                    f"Storage profile {profile.name!r} references unregistered provider "
                    f"{profile.provider!r} (scheme {profile.scheme!r})."
                )
            return prov, profile

        prov = _PROVIDERS_BY_SCHEME.get(ref.scheme)
        if prov is None:
            known = ", ".join(sorted(_PROVIDERS_BY_SCHEME)) or "(none)"
            raise StorageConfigError(
                f"Unknown storage scheme {ref.scheme!r}. Supported schemes: {known}."
            )
        return prov, None


def parse_ref(
    target: Union[str, Path, StorageRef],
    *,
    profile: Optional[str] = None,
    kind: Optional[str] = None,
    version: Optional[str] = None,
    digest: Optional[str] = None,
) -> StorageRef:
    """Parse a URI, local path, or :class:`StorageRef` into a normalized :class:`StorageRef`."""
    if isinstance(target, StorageRef):
        return StorageRef(
            scheme=target.scheme,
            location=target.location,
            provider=target.provider,
            profile=profile if profile is not None else target.profile,
            kind=kind if kind is not None else target.kind,
            version=version if version is not None else target.version,
            digest=digest if digest is not None else target.digest,
        )

    if isinstance(target, Path):
        resolved_loc = str(target.expanduser())
        inferred_kind = kind or ("prefix" if str(target).endswith("/") else "host_path")
        return StorageRef(
            scheme="file",
            location=resolved_loc,
            provider="local",
            profile=profile,
            kind=inferred_kind,
            version=version,
            digest=digest,
        )

    if not isinstance(target, str) or not target.strip():
        raise StorageConfigError(
            "storage.ref() target must be a non-empty URI, Path, or StorageRef."
        )

    raw = target.strip()
    if "://" not in raw:
        # Bare local filesystem path (e.g. "/data/file.bin" or "./runs/")
        if "?" in raw or "#" in raw:
            raise StorageConfigError(
                f"Storage path {raw!r} must not contain query strings or fragments."
            )
        inferred_kind = kind or ("prefix" if raw.endswith("/") else "host_path")
        return StorageRef(
            scheme="file",
            location=raw,
            provider="local",
            profile=profile,
            kind=inferred_kind,
            version=version,
            digest=digest,
        )

    reject_secrets_in_uri(raw)
    parsed = urllib.parse.urlsplit(raw)
    scheme = parsed.scheme.lower()
    with _LOCK:
        known_schemes = set(_PROVIDERS_BY_SCHEME)
        if profile is not None:
            prof_obj = get_profile(profile)
            if prof_obj.scheme != scheme:
                raise StorageConfigError(
                    f"Storage profile {profile!r} expects scheme {prof_obj.scheme!r}, "
                    f"got {scheme!r}."
                )
            known_schemes.add(prof_obj.scheme)
            provider_name = prof_obj.provider
        else:
            prov_obj = _PROVIDERS_BY_SCHEME.get(scheme)
            provider_name = prov_obj.name if prov_obj is not None else scheme

    if scheme not in known_schemes:
        known_str = ", ".join(sorted(known_schemes)) or "(none)"
        raise StorageConfigError(
            f"Unknown storage scheme {scheme!r} in {raw!r}. Registered schemes: {known_str}."
        )

    if scheme in ("file", "local", "worker"):
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            raise StorageConfigError(
                f"{scheme}:// URI must not specify remote host {parsed.netloc!r}; got {raw!r}."
            )
        location = urllib.parse.unquote(parsed.path)
        default_kind = "host_path" if scheme == "worker" else "file"
        inferred_kind = kind or ("prefix" if location.endswith("/") else default_kind)
    elif scheme in ("volume", "modal"):
        location = parsed.netloc + parsed.path
        inferred_kind = kind or "volume"
    else:
        if not parsed.netloc:
            raise StorageConfigError(f"{scheme}:// URI must include a bucket/host; got {raw!r}.")
        location = parsed.netloc + urllib.parse.unquote(parsed.path)
        inferred_kind = kind or ("prefix" if raw.endswith("/") else "file")

    return StorageRef(
        scheme=scheme,
        location=location,
        provider=provider_name,
        profile=profile,
        kind=inferred_kind,
        version=version,
        digest=digest,
    )

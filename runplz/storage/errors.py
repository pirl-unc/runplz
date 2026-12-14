"""Typed error hierarchy for ``runplz.storage``.

Every exception exposes :attr:`StorageError.retryable` so callers and drivers
know mechanically which failures are safe to retry vs terminal.
"""

__all__ = [
    "StorageError",
    "StorageConfigError",
    "StorageNotFoundError",
    "StoragePermissionError",
    "StorageUnsupportedError",
    "StorageConflictError",
    "StorageTransientError",
    "StorageIntegrityError",
]


class StorageError(RuntimeError):
    """Base error for all ``runplz.storage`` operations."""

    retryable: bool = False


class StorageConfigError(StorageError, ValueError):
    """Unknown scheme, ambiguous/unknown profile, invalid URI, or disallowed secrets."""

    retryable: bool = False


class StorageNotFoundError(StorageError, FileNotFoundError):
    """Target object, prefix, path, or volume does not exist."""

    retryable: bool = False


class StoragePermissionError(StorageError, PermissionError):
    """Caller is not authorized to perform the requested storage operation."""

    retryable: bool = False


class StorageUnsupportedError(StorageError):
    """Provider or profile does not support the requested capability or operation."""

    retryable: bool = False


class StorageConflictError(StorageError):
    """Version/generation mismatch or destination already exists under conflict policy."""

    retryable: bool = False


class StorageTransientError(StorageError):
    """Temporary transport, throttling, or backend availability error (safe to retry)."""

    retryable: bool = True


class StorageIntegrityError(StorageError):
    """Observed content digest or byte count failed verification."""

    retryable: bool = False

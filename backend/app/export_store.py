import os
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path
import pandas as pd


DEFAULT_TTL_SECONDS = 3600
DEFAULT_MAX_EXPORTS = 200
ORPHAN_CLEANUP_INTERVAL_SECONDS = 30.0

# Strict validation pattern for download IDs: 16 to 64 alphanumeric characters, hyphens, or underscores
ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{16,64}$")

# Spreadsheet formula-injection triggers for string cells
_DANGEROUS_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_PURE_NUMERIC_STR = re.compile(r"^[+-]\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")

# Re-entrant lock guarding _EXPORTS metadata, throttle state, and disk cleanup operations
_EXPORT_LOCK = threading.RLock()
_last_orphan_cleanup_at: float = 0.0

# In-memory registry for download metadata:
# download_id -> { "path": Path, "filename": str, "owner_session_id": str | None, "created_at": float, "ttl": int }
_EXPORTS: dict[str, dict] = {}


class ExportOwnershipError(PermissionError):
    """Raised when a session attempts to access an export owned by another session."""


class ExportCapacityError(RuntimeError):
    """Raised when active temporary export storage reaches its configured capacity."""


def _read_positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
        return value if value > 0 else default
    except ValueError:
        return default


def get_export_ttl() -> int:
    """Return configured default TTL for temporary exports in seconds (default: 3600)."""
    return _read_positive_int_env("INSIGHTFORGE_EXPORT_TTL", DEFAULT_TTL_SECONDS)


def get_max_exports() -> int:
    """Return configured maximum number of active temporary exports (default: 200)."""
    return _read_positive_int_env("INSIGHTFORGE_MAX_EXPORTS", DEFAULT_MAX_EXPORTS)


def _ensure_secure_export_dir(export_dir: Path) -> Path:
    """
    Create and enforce restrictive 0700 permissions on the export directory.
    Rejects symlinked export directories.
    """
    if export_dir.exists() and export_dir.is_symlink():
        raise ValueError("Export directory must not be a symlink.")

    export_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(export_dir, 0o700)
    except OSError:
        pass
    return export_dir.resolve()


# Dedicated temporary export directory (mode 0700)
EXPORT_DIR = _ensure_secure_export_dir(
    Path(
        os.environ.get("INSIGHTFORGE_EXPORT_DIR")
        or (Path(tempfile.gettempdir()) / "insightforge_clean_exports")
    )
)


def _validate_and_resolve_path(download_id: str) -> Path:
    """
    Validate download ID format, reject symlinks, and resolve safely inside EXPORT_DIR.
    Prevents path traversal and symlink attacks.
    """
    if not isinstance(download_id, str) or not ID_PATTERN.match(download_id):
        raise ValueError("Invalid download ID format.")

    export_root = _ensure_secure_export_dir(EXPORT_DIR)
    candidate = export_root / f"{download_id}.csv"

    if candidate.is_symlink():
        raise ValueError("Symlink export files are not permitted.")

    target = candidate.resolve()

    try:
        target.relative_to(export_root)
    except ValueError:
        raise ValueError("Path traversal attempt detected.")

    return target


def sanitize_download_filename(original_filename: str | None = None) -> str:
    """
    Generate a clean, safe, and descriptive download filename like 'original_cleaned.csv'.
    Never used as a filesystem path.
    """
    if not original_filename:
        return "cleaned_dataset.csv"

    base = os.path.basename(original_filename.strip())
    base = re.sub(r"\.csv$", "", base, flags=re.IGNORECASE).strip()
    # Remove characters unsafe for filesystems or HTTP headers
    base = re.sub(r'[\\/*?:"<>|\r\n\t;]', "", base).strip()

    if not base:
        return "cleaned_dataset.csv"

    return f"{base}_cleaned.csv"


def _sanitize_csv_text_value(value):
    """
    Neutralize potential spreadsheet formula injection in string values while
    leaving ordinary numeric values and numeric strings intact.
    """
    if not isinstance(value, str) or not value:
        return value

    if value.startswith(_DANGEROUS_PREFIXES):
        if _PURE_NUMERIC_STR.match(value):
            return value
        return "'" + value

    return value


def _sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of df safe for CSV export with formula-injection neutralization
    applied only to text/object/category columns and column names.
    Numeric, boolean, and datetime columns are preserved unchanged.
    """
    safe_df = df.copy()
    safe_df.columns = [
        _sanitize_csv_text_value(col) if isinstance(col, str) else col
        for col in safe_df.columns
    ]

    for col in safe_df.columns:
        dtype = safe_df[col].dtype
        if (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            if isinstance(dtype, pd.CategoricalDtype):
                new_cats = [_sanitize_csv_text_value(c) for c in safe_df[col].cat.categories]
                safe_df[col] = safe_df[col].cat.rename_categories(new_cats)
            else:
                safe_df[col] = safe_df[col].map(_sanitize_csv_text_value)

    return safe_df


def _verify_owner(meta: dict, owner_session_id: str | None) -> None:
    """
    Verify export ownership using constant-time comparison.
    """
    stored_owner = meta.get("owner_session_id")
    if stored_owner is None and owner_session_id is None:
        return

    if (
        not isinstance(stored_owner, str)
        or not isinstance(owner_session_id, str)
        or not stored_owner
        or not owner_session_id
        or not secrets.compare_digest(stored_owner, owner_session_id)
    ):
        raise ExportOwnershipError("Access denied for this export.")


def save_cleaned_export(
    df: pd.DataFrame,
    original_filename: str | None = None,
    ttl_seconds: int | None = None,
    owner_session_id: str | None = None,
) -> tuple[str, str, Path]:
    """
    Export the cleaned DataFrame to a 0600 CSV file inside the 0700 export directory,
    sanitizing string cells against spreadsheet formula injection and binding ownership
    to owner_session_id.

    Returns:
        (download_id, download_filename, export_path)
    """
    owner = None
    if owner_session_id is not None:
        if not isinstance(owner_session_id, str) or not owner_session_id.strip():
            raise ValueError("owner_session_id must be a non-empty string.")
        owner = owner_session_id.strip()

    effective_ttl = get_export_ttl() if ttl_seconds is None else ttl_seconds
    max_exports = get_max_exports()
    download_filename = sanitize_download_filename(original_filename)
    csv_text = _sanitize_dataframe_for_csv(df).to_csv(index=False, encoding="utf-8")
    # Include UTF-8 BOM so Excel (macOS/Windows) and Apple Numbers detect UTF-8
    # instead of falling back to MacRoman / Windows-1252 (e.g. 'Caf√© Espresso').
    csv_bytes = csv_text.encode("utf-8-sig")

    with _EXPORT_LOCK:
        # Proactively clean up expired files and metadata before writing a new one
        cleanup_expired_exports()

        if len(_EXPORTS) >= max_exports:
            raise ExportCapacityError(
                "Server export capacity reached. Please try again later."
            )

        download_id = secrets.token_urlsafe(32)
        export_path = _validate_and_resolve_path(download_id)

        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(export_path), flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(csv_bytes)
        except Exception:
            export_path.unlink(missing_ok=True)
            raise

        try:
            os.chmod(export_path, 0o600)
        except OSError:
            pass

        _EXPORTS[download_id] = {
            "path": export_path,
            "filename": download_filename,
            "owner_session_id": owner,
            "created_at": time.time(),
            "ttl": effective_ttl,
        }

    return download_id, download_filename, export_path


def get_cleaned_export(
    download_id: str,
    owner_session_id: str | None = None,
) -> tuple[Path, str]:
    """
    Retrieve export path and download filename after verifying TTL, metadata registration,
    symlink safety, and ownership. Does NOT fall back to unregistered files on disk.
    """
    with _EXPORT_LOCK:
        cleanup_expired_exports()
        export_path = _validate_and_resolve_path(download_id)
        now = time.time()

        meta = _EXPORTS.get(download_id)
        if meta is None:
            raise KeyError("Export not found.")

        if now - meta["created_at"] > meta["ttl"]:
            delete_cleaned_export(download_id)
            raise KeyError("Export has expired.")

        _verify_owner(meta, owner_session_id)

        if not export_path.exists() or export_path.is_symlink() or not export_path.is_file():
            delete_cleaned_export(download_id)
            raise KeyError("Export file is missing on disk.")

        return export_path, meta["filename"]


def cleanup_expired_exports(
    max_age_seconds: int | None = None,
    force_orphan_scan: bool = False,
) -> int:
    """
    Remove expired CSV exports from memory and disk.
    Orphan/symlink directory scans are throttled to at most once every
    ORPHAN_CLEANUP_INTERVAL_SECONDS (default: 30s) on request paths unless
    force_orphan_scan=True or an explicit max_age_seconds is provided.
    Thread-safe.
    """
    global _last_orphan_cleanup_at
    now = time.time()
    mono_now = time.monotonic()
    purged_count = 0
    effective_default_ttl = get_export_ttl() if max_age_seconds is None else max_age_seconds

    with _EXPORT_LOCK:
        # 1. Always clean expired in-memory tracked entries and their paired files (no dir scan)
        expired_ids = []
        for d_id, meta in list(_EXPORTS.items()):
            effective_ttl = (
                max_age_seconds
                if max_age_seconds is not None
                else meta.get("ttl", effective_default_ttl)
            )
            if now - meta["created_at"] > effective_ttl:
                expired_ids.append(d_id)

        for d_id in expired_ids:
            meta = _EXPORTS.pop(d_id, None)
            if meta and isinstance(meta.get("path"), Path):
                try:
                    meta["path"].unlink(missing_ok=True)
                    purged_count += 1
                except OSError:
                    pass

        # 2. Throttle expensive disk directory scans for untracked orphans / symlinks
        should_scan = (
            force_orphan_scan
            or max_age_seconds is not None
            or _last_orphan_cleanup_at == 0.0
            or (mono_now - _last_orphan_cleanup_at) >= ORPHAN_CLEANUP_INTERVAL_SECONDS
        )
        if should_scan:
            _last_orphan_cleanup_at = mono_now
            tracked_paths = {
                meta["path"]
                for meta in _EXPORTS.values()
                if isinstance(meta.get("path"), Path)
            }
            try:
                for f in EXPORT_DIR.glob("*.csv"):
                    try:
                        if f.is_symlink():
                            f.unlink(missing_ok=True)
                            purged_count += 1
                        elif f not in tracked_paths and now - f.stat().st_mtime > effective_default_ttl:
                            f.unlink(missing_ok=True)
                            purged_count += 1
                    except OSError:
                        pass
            except OSError:
                pass

    return purged_count


def delete_cleaned_export(download_id: str) -> bool:
    """
    Explicitly delete an export file and its metadata. Thread-safe.
    """
    with _EXPORT_LOCK:
        meta = _EXPORTS.pop(download_id, None)
        deleted = False
        try:
            p = _validate_and_resolve_path(download_id)
            if p.exists():
                p.unlink()
                deleted = True
        except Exception:
            pass
        return deleted or (meta is not None)


def clear_all_exports() -> int:
    """
    Clear all exports in memory and on disk. Used for testing isolation. Thread-safe.
    """
    global _last_orphan_cleanup_at
    with _EXPORT_LOCK:
        _EXPORTS.clear()
        _last_orphan_cleanup_at = 0.0
        count = 0
        try:
            for f in EXPORT_DIR.glob("*.csv"):
                try:
                    f.unlink()
                    count += 1
                except OSError:
                    pass
        except OSError:
            pass
        return count

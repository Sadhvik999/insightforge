import os
import re
import math
import time
import json
import uuid
import secrets
import threading
import copy
import socket
import urllib.parse
import ipaddress
from dataclasses import dataclass
import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError
from urllib3.poolmanager import PoolManager
from urllib3.util.timeout import _DEFAULT_TIMEOUT as _URLLIB3_DEFAULT_TIMEOUT


# Default provider constants
DEFAULT_PROVIDER = os.environ.get("DEFAULT_AI_PROVIDER", "ollama")
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.environ.get("DEFAULT_OLLAMA_MODEL", "qwen2.5:1.5b")

DEFAULT_OPENAI_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
DEFAULT_OPENAI_MODEL = os.environ.get("DEFAULT_OPENAI_MODEL", "gpt-4o-mini")

# Lifecycle defaults (read dynamically via helpers so env changes take effect)
DEFAULT_SESSION_TTL_SECONDS = 3600
DEFAULT_MAX_SESSIONS = 1000
DEFAULT_MAX_RATE_LIMIT_KEYS = 10000
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60
DEFAULT_SESSION_RATE_LIMIT = 10
DEFAULT_INSPECT_RATE_LIMIT = 20
DEFAULT_CLEAN_RATE_LIMIT = 10
DEFAULT_DOWNLOAD_RATE_LIMIT = 30
DEFAULT_ANALYZE_RATE_LIMIT = 15
DEFAULT_CONFIG_TEST_IP_RATE_LIMIT = 20
DEFAULT_CONFIG_TEST_SESSION_RATE_LIMIT = 10


def _read_positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
        return value if value > 0 else default
    except ValueError:
        return default


def get_session_ttl() -> int:
    """Return configured session inactivity TTL in seconds (default: 3600)."""
    return _read_positive_int_env("INSIGHTFORGE_SESSION_TTL", DEFAULT_SESSION_TTL_SECONDS)


def get_max_sessions() -> int:
    """Return configured maximum number of active sessions (default: 1000)."""
    return _read_positive_int_env("INSIGHTFORGE_MAX_SESSIONS", DEFAULT_MAX_SESSIONS)


def get_max_rate_limit_keys() -> int:
    """Return configured maximum tracked rate-limit keys (default: 10000)."""
    return _read_positive_int_env("INSIGHTFORGE_MAX_RATE_LIMIT_KEYS", DEFAULT_MAX_RATE_LIMIT_KEYS)


def get_rate_limit_window_seconds() -> int:
    """Return configured sliding window duration in seconds (default: 60)."""
    return _read_positive_int_env("INSIGHTFORGE_RATE_LIMIT_WINDOW_SECONDS", DEFAULT_RATE_LIMIT_WINDOW_SECONDS)


def get_session_rate_limit() -> int:
    """Return max POST /config/session requests per IP per window (default: 10)."""
    return _read_positive_int_env("INSIGHTFORGE_SESSION_RATE_LIMIT", DEFAULT_SESSION_RATE_LIMIT)


def get_inspect_rate_limit() -> int:
    """Return max POST /inspect requests per identity per window (default: 20)."""
    return _read_positive_int_env("INSIGHTFORGE_INSPECT_RATE_LIMIT", DEFAULT_INSPECT_RATE_LIMIT)


def get_clean_rate_limit() -> int:
    """Return max POST /clean requests per identity per window (default: 10)."""
    return _read_positive_int_env("INSIGHTFORGE_CLEAN_RATE_LIMIT", DEFAULT_CLEAN_RATE_LIMIT)


def get_download_rate_limit() -> int:
    """Return max GET /clean/download requests per session per window (default: 30)."""
    return _read_positive_int_env("INSIGHTFORGE_DOWNLOAD_RATE_LIMIT", DEFAULT_DOWNLOAD_RATE_LIMIT)


def get_analyze_rate_limit() -> int:
    """Return max POST /analyze requests per session per window (default: 15)."""
    return _read_positive_int_env("INSIGHTFORGE_ANALYZE_RATE_LIMIT", DEFAULT_ANALYZE_RATE_LIMIT)


def get_config_test_ip_rate_limit() -> int:
    """Return max POST /config/test requests per IP per window (default: 20)."""
    return _read_positive_int_env("INSIGHTFORGE_CONFIG_TEST_IP_RATE_LIMIT", DEFAULT_CONFIG_TEST_IP_RATE_LIMIT)


def get_config_test_session_rate_limit() -> int:
    """Return max POST /config/test requests per session per window (default: 10)."""
    return _read_positive_int_env("INSIGHTFORGE_CONFIG_TEST_SESSION_RATE_LIMIT", DEFAULT_CONFIG_TEST_SESSION_RATE_LIMIT)


class SessionCapacityError(RuntimeError):
    """Raised when the active session registry reaches its configured capacity."""

# Environment configuration for local loopback development endpoints
# Default is FALSE for production safety.
# In production, loopback (localhost, 127.0.0.1, ::1) is rejected to prevent SSRF against host services.
# For local developer testing with local Ollama or local model runners (vLLM, LM Studio), set:
#     export ALLOW_LOCAL_CUSTOM_API=true
def is_local_api_allowed() -> bool:
    """
    Check if local inference endpoints (loopback destinations: localhost, 127.0.0.1, ::1)
    are permitted. Default is False for production safety.
    To enable local development inference (e.g. local Ollama or vLLM), set:
        export ALLOW_LOCAL_CUSTOM_API=true
    """
    return os.environ.get("ALLOW_LOCAL_CUSTOM_API", "false").strip().lower() in ("true", "1", "yes")

ALLOW_LOCAL_CUSTOM_API = is_local_api_allowed()

# Known cloud metadata hostnames and IP addresses to block unconditionally
CLOUD_METADATA_HOSTNAMES = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
    "169.254.169.254",
})

CLOUD_METADATA_IPS = frozenset({
    "169.254.169.254",
    "fd00:ec2::254",
})

# Re-entrant lock for thread-safe concurrent session dictionary access
_SESSION_LOCK = threading.RLock()

# Connection test rate limiting tracking:
# key -> list of request timestamps within current sliding window
_TEST_RATE_LIMITS: dict[str, list[float]] = {}
_TEST_RATE_LIMIT_WINDOWS: dict[str, int] = {}
_TEST_RATE_LIMIT_LOCK = threading.RLock()


def cleanup_expired_rate_limits(
    window_seconds: int = 60,
    now: float | None = None
) -> int:
    """
    Remove expired timestamps and empty identifier buckets from _TEST_RATE_LIMITS.
    Returns the number of identifier keys deleted. Thread-safe.
    """
    current_time = time.time() if now is None else now
    removed_keys = 0
    with _TEST_RATE_LIMIT_LOCK:
        for key in list(_TEST_RATE_LIMITS.keys()):
            key_window = _TEST_RATE_LIMIT_WINDOWS.get(key, window_seconds)
            cutoff = current_time - key_window
            valid_timestamps = [ts for ts in _TEST_RATE_LIMITS[key] if ts > cutoff]
            if valid_timestamps:
                _TEST_RATE_LIMITS[key] = valid_timestamps
            else:
                _TEST_RATE_LIMITS.pop(key, None)
                _TEST_RATE_LIMIT_WINDOWS.pop(key, None)
                removed_keys += 1
    return removed_keys


def check_rate_limit(
    identifier: str,
    max_requests: int = 10,
    window_seconds: int = 60
) -> tuple[bool, int]:
    """
    Shared thread-safe sliding-window rate limiter.
    Prunes expired buckets on check and enforces INSIGHTFORGE_MAX_RATE_LIMIT_KEYS
    to prevent unbounded memory growth from unique IPs or session IDs.

    Returns:
        (allowed, retry_after_seconds): retry_after_seconds is 0 when allowed.
    """
    if not identifier:
        return False, max(1, int(window_seconds))

    effective_window = max(1, int(window_seconds))
    now = time.time()
    max_keys = get_max_rate_limit_keys()
    with _TEST_RATE_LIMIT_LOCK:
        cleanup_expired_rate_limits(window_seconds=effective_window, now=now)

        if identifier not in _TEST_RATE_LIMITS and len(_TEST_RATE_LIMITS) >= max_keys:
            return False, effective_window

        timestamps = _TEST_RATE_LIMITS.get(identifier, [])
        cutoff = now - effective_window
        valid_timestamps = [ts for ts in timestamps if ts > cutoff]
        if len(valid_timestamps) >= max_requests:
            _TEST_RATE_LIMITS[identifier] = valid_timestamps
            _TEST_RATE_LIMIT_WINDOWS[identifier] = effective_window
            oldest = valid_timestamps[0]
            retry_after = max(1, int(math.ceil(effective_window - (now - oldest))))
            return False, retry_after

        valid_timestamps.append(now)
        _TEST_RATE_LIMITS[identifier] = valid_timestamps
        _TEST_RATE_LIMIT_WINDOWS[identifier] = effective_window
        return True, 0


def check_connection_test_rate_limit(
    identifier: str,
    max_requests: int = 10,
    window_seconds: int = 60
) -> bool:
    """
    Backward-compatible boolean wrapper around check_rate_limit().
    """
    allowed, _ = check_rate_limit(
        identifier=identifier,
        max_requests=max_requests,
        window_seconds=window_seconds
    )
    return allowed


def reset_connection_test_rate_limits() -> None:
    """Clear all connection test rate limit counters (used for test isolation)."""
    with _TEST_RATE_LIMIT_LOCK:
        _TEST_RATE_LIMITS.clear()
        _TEST_RATE_LIMIT_WINDOWS.clear()

# --------------------------------------------------------------------------
# Multi-User Session Architecture & Concurrency Model:
#
# InsightForge utilizes an in-memory, thread-safe session registry guarded by
# an RLock (_SESSION_LOCK):
# - _ISSUED_SESSIONS: Authoritative server-issued session tokens with TTL metadata.
# - _USER_SESSIONS: Active user-configured provider credentials and parameters.
#
# Architectural Scope & Limitations:
# 1. Single-Worker Model: This in-memory design is authoritative when running
#    a single Uvicorn process/worker (standard for local analytics and development).
# 2. Multi-Worker & Distributed Deployments: In a production cluster running
#    multiple Uvicorn workers or distributed container replicas, in-memory state
#    is isolated per process. In such environments, this session registry should
#    be backed by a shared distributed cache (e.g., Redis or a dedicated database)
#    with identical TTL-based expiration and token verification semantics.
# 3. Anonymous Session Issuance Considerations:
#    In production environments where /config/session is publicly reachable,
#    unauthenticated session creation should be fronted by an API gateway, CDN
#    rate limiting (e.g. Cloudflare Turnstile/WAF), or IP-based issuance throttling
#    to prevent memory exhaustion from anonymous session allocation.
# --------------------------------------------------------------------------

# Authoritative registry of session tokens issued by the server:
# session_id -> { "created_at": float, "last_active": float, "ttl": int }
_ISSUED_SESSIONS: dict[str, dict] = {}

# In-memory session configuration registry:
# session_id -> { provider, api_key, model, base_url, created_at, last_active }
_USER_SESSIONS: dict[str, dict] = {}

# Session ID format constraints: 8-64 alphanumeric, hyphen, or underscore characters
SESSION_ID_REGEX = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")
RESERVED_SESSION_IDS = frozenset({
    "admin",
    "administrator",
    "root",
    "default",
    "system",
    "test",
    "guest",
    "null",
    "undefined",
    "user",
    "anonymous",
})


def generate_session_id() -> str:
    """Generate a cryptographically random 256-bit session token."""
    return secrets.token_hex(32)


def issue_session_token(ttl_seconds: int | None = None) -> str:
    """
    Generate, register, and return an authoritative cryptographically secure session token.
    Uses 256 bits of entropy via secrets.token_hex(32).
    Purges expired sessions first and enforces INSIGHTFORGE_MAX_SESSIONS without
    evicting currently active sessions.
    """
    effective_ttl = get_session_ttl() if ttl_seconds is None else ttl_seconds
    token = secrets.token_hex(32)
    now = time.time()
    max_sessions = get_max_sessions()
    with _SESSION_LOCK:
        cleanup_expired_sessions()
        if len(_ISSUED_SESSIONS) >= max_sessions:
            raise SessionCapacityError("Server session capacity reached. Please try again later.")
        _ISSUED_SESSIONS[token] = {
            "created_at": now,
            "last_active": now,
            "ttl": effective_ttl
        }
    return token


def register_session_token(session_id: str, ttl_seconds: int | None = None) -> str:
    """
    Register a specific valid session token into the authoritative registry.
    Useful for internal registration or testing fixtures.
    Purges expired sessions first and enforces INSIGHTFORGE_MAX_SESSIONS for new entries.
    """
    effective_ttl = get_session_ttl() if ttl_seconds is None else ttl_seconds
    valid_id = validate_session_id(session_id)
    now = time.time()
    max_sessions = get_max_sessions()
    with _SESSION_LOCK:
        cleanup_expired_sessions()
        if valid_id not in _ISSUED_SESSIONS and len(_ISSUED_SESSIONS) >= max_sessions:
            raise SessionCapacityError("Server session capacity reached. Please try again later.")
        _ISSUED_SESSIONS[valid_id] = {
            "created_at": now,
            "last_active": now,
            "ttl": effective_ttl
        }
    return valid_id


def verify_session_token(session_id: str | None, max_age_seconds: int | None = None) -> str:
    """
    Verify that a session token is well-formed, exists in the authoritative registry,
    and has not expired. Updates the last_active timestamp on successful verification
    and cleans up other expired sessions.
    Raises ValueError with a clear message if unissued, invalid, or expired.
    """
    if not session_id or not isinstance(session_id, str):
        raise ValueError("session_id is required and must be a non-empty string.")

    valid_id = validate_session_id(session_id)
    effective_max_age = get_session_ttl() if max_age_seconds is None else max_age_seconds

    with _SESSION_LOCK:
        if valid_id not in _ISSUED_SESSIONS:
            cleanup_expired_sessions()
            raise ValueError(
                "Invalid or unissued session token. Please obtain a valid session from /config/session."
            )

        meta = _ISSUED_SESSIONS[valid_id]
        now = time.time()
        ttl = meta.get("ttl", effective_max_age)

        if now - meta.get("last_active", now) > ttl:
            # Purge expired session from both registries and clean up other stale entries
            _ISSUED_SESSIONS.pop(valid_id, None)
            _USER_SESSIONS.pop(valid_id, None)
            cleanup_expired_sessions()
            raise ValueError("Session token has expired. Please obtain a new session.")

        meta["last_active"] = now
        if valid_id in _USER_SESSIONS:
            _USER_SESSIONS[valid_id]["last_active"] = now
        cleanup_expired_sessions()
        return valid_id


def is_session_issued(session_id: str | None, max_age_seconds: int = 3600) -> bool:
    """Check if session is currently valid, registered, and active without raising."""
    if not session_id:
        return False
    try:
        verify_session_token(session_id, max_age_seconds=max_age_seconds)
        return True
    except ValueError:
        return False


def validate_session_id(session_id: str | None) -> str:
    """
    Validate that a session ID meets cryptographic safety requirements:
    - Must be a non-empty string of 8-64 alphanumeric, hyphen, or underscore characters
    - Must not match common reserved or predictable names
    - Prevents path traversal and parameter injection attacks
    """
    if not session_id or not isinstance(session_id, str):
        raise ValueError("session_id must be a non-empty string.")

    cleaned = session_id.strip()
    if not SESSION_ID_REGEX.match(cleaned):
        raise ValueError(
            "Invalid session_id format: must be 8-64 characters (alphanumeric, hyphens, underscores)."
        )

    if cleaned.lower() in RESERVED_SESSION_IDS:
        raise ValueError("Invalid session_id: reserved identifiers are not permitted.")

    return cleaned


@dataclass(frozen=True)
class PinnedEndpoint:
    """Validated outbound endpoint paired with its pre-resolved, verified IP addresses."""
    normalized_url: str
    scheme: str
    hostname: str
    port: int
    pinned_ips: tuple[str, ...]
    is_local_allowed: bool = False


def is_ip_private_or_restricted(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """
    Check if an IPv4 or IPv6 address is private, loopback, link-local, multicast,
    reserved, unspecified, non-global (e.g. CGNAT 100.64.0.0/10), IPv4-mapped to a
    restricted address, or belongs to a known cloud metadata address.
    """
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        if is_ip_private_or_restricted(ip_obj.ipv4_mapped):
            return True

    ip_str = str(ip_obj).lower()
    if ip_str in CLOUD_METADATA_IPS:
        return True

    return (
        not ip_obj.is_global
        or ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _is_loopback_hostname(lowered_host: str) -> bool:
    return lowered_host == "localhost" or lowered_host.endswith(".localhost")


def _resolve_tcp_ips(hostname: str, port: int) -> list[str]:
    """Resolve hostname for TCP sockets and return deduplicated IP strings preserving order."""
    try:
        addr_info = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise ValueError("Could not resolve provider host.")
    except Exception:
        raise ValueError("DNS resolution failed for provider host.")

    if not addr_info:
        raise ValueError("Provider host did not resolve to any IP addresses.")

    seen: set[str] = set()
    ips: list[str] = []
    for entry in addr_info:
        raw_ip = entry[4][0]
        if not isinstance(raw_ip, str) or "%" in raw_ip:
            raise ValueError("Provider host resolved to an unsupported IP address format.")
        if raw_ip not in seen:
            seen.add(raw_ip)
            ips.append(raw_ip)
    return ips


def _resolve_and_pin_local_loopback(
    hostname: str,
    port: int,
    ip_literal_obj: ipaddress.IPv4Address | ipaddress.IPv6Address | None,
    allow_local: bool,
) -> tuple[str, ...]:
    """
    Validate the explicit local loopback exception (used for local Ollama / vLLM / LM Studio).
    When enabled via ALLOW_LOCAL_CUSTOM_API=true, still ensures every resolved address is
    strictly loopback so *.localhost or modified DNS cannot reach LAN or metadata services.
    """
    if not allow_local:
        raise ValueError(
            "Localhost/loopback destinations are disabled by policy. "
            "Set ALLOW_LOCAL_CUSTOM_API=true in environment for local development."
        )

    if ip_literal_obj is not None:
        return (str(ip_literal_obj),)

    raw_ips = _resolve_tcp_ips(hostname, port)
    pinned: list[str] = []
    for ip_str in raw_ips:
        try:
            resolved_ip = ipaddress.ip_address(ip_str)
        except ValueError:
            raise ValueError("Localhost destination resolved to an invalid IP address.")
        # Unwrap IPv4-mapped IPv6 before checking loopback
        check_ip = (
            resolved_ip.ipv4_mapped
            if isinstance(resolved_ip, ipaddress.IPv6Address) and resolved_ip.ipv4_mapped is not None
            else resolved_ip
        )
        if not check_ip.is_loopback:
            raise ValueError(
                "Localhost destination resolved to a non-loopback IP address and was blocked."
            )
        pinned.append(str(resolved_ip))

    return tuple(pinned)


def _resolve_and_pin_remote_endpoint(
    hostname: str,
    port: int,
    scheme: str,
    ip_literal_obj: ipaddress.IPv4Address | ipaddress.IPv6Address | None,
) -> tuple[str, ...]:
    """
    Validate a remote provider endpoint: requires HTTPS and rejects any destination
    whose literal IP or ANY resolved DNS IP is private, loopback, link-local, reserved,
    multicast, unspecified, non-global, or cloud metadata.
    """
    if scheme != "https":
        raise ValueError("Provider endpoints for remote destinations must use HTTPS.")

    if ip_literal_obj is not None:
        if is_ip_private_or_restricted(ip_literal_obj):
            raise ValueError(
                "Destination IP is in a private, link-local, or restricted range."
            )
        return (str(ip_literal_obj),)

    raw_ips = _resolve_tcp_ips(hostname, port)
    pinned: list[str] = []
    for ip_str in raw_ips:
        try:
            resolved_ip = ipaddress.ip_address(ip_str)
        except ValueError:
            raise ValueError("Provider host resolved to an invalid IP address.")

        if is_ip_private_or_restricted(resolved_ip):
            raise ValueError(
                "Host resolves to restricted IP address and was blocked."
            )
        pinned.append(str(resolved_ip))

    return tuple(pinned)


def resolve_and_pin_endpoint(url: str | None, allow_local: bool | None = None) -> PinnedEndpoint:
    """
    Parse, validate, and DNS-pin a Base URL (Custom API, Ollama, OpenAI-compatible).
    - Parses with urllib.parse.urlsplit
    - Rejects malformed URLs, unsupported schemes, embedded credentials, invalid ports,
      and cloud metadata hostnames
    - Clearly separates the trusted local loopback exception (only when ALLOW_LOCAL_CUSTOM_API=true)
      from remote endpoint validation (HTTPS + strictly public resolved IPs)
    - Rejects mixed public + restricted DNS responses
    - Returns an immutable PinnedEndpoint whose pinned_ips are used directly by _PinnedDNSHTTPAdapter
      so the underlying TCP socket never performs a second DNS lookup
    """
    if not url or not isinstance(url, str):
        raise ValueError("A valid Base URL starting with http:// or https:// is required.")

    cleaned = url.strip()
    if not cleaned:
        raise ValueError("A valid Base URL starting with http:// or https:// is required.")

    if allow_local is None:
        allow_local = is_local_api_allowed()

    try:
        parsed = urllib.parse.urlsplit(cleaned)
    except Exception:
        raise ValueError("Malformed Base URL.")

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            "A valid Base URL starting with http:// or https:// is required. Unsupported URL scheme."
        )

    if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
        raise ValueError("Base URL must not contain embedded user credentials.")

    if parsed.query or parsed.fragment or "?" in cleaned or "#" in cleaned:
        raise ValueError("Base URL must not contain query parameters or fragments.")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Base URL must contain a valid host.")

    try:
        explicit_port = parsed.port
    except ValueError:
        raise ValueError("URL contains an invalid port number.")

    if explicit_port is not None and not (1 <= explicit_port <= 65535):
        raise ValueError(f"Port {explicit_port} is out of valid range (1-65535).")

    default_port = 443 if scheme == "https" else 80
    port = explicit_port if explicit_port is not None else default_port
    lowered_host = hostname.lower().strip("[]").rstrip(".")

    if lowered_host in CLOUD_METADATA_HOSTNAMES:
        raise ValueError("Destination is a blocked cloud metadata service.")

    if "%" in lowered_host:
        raise ValueError("Base URL must not contain an IPv6 zone identifier.")

    norm_host = f"[{lowered_host}]" if ":" in lowered_host else lowered_host
    norm_netloc = norm_host if port == default_port else f"{norm_host}:{port}"
    norm_path = parsed.path.rstrip("/")
    normalized_url = urllib.parse.urlunsplit((scheme, norm_netloc, norm_path, "", ""))

    ip_literal_obj = None
    try:
        ip_literal_obj = ipaddress.ip_address(lowered_host)
    except ValueError:
        ip_literal_obj = None

    is_loopback_target = (
        (ip_literal_obj is not None and (
            ip_literal_obj.is_loopback
            or (
                isinstance(ip_literal_obj, ipaddress.IPv6Address)
                and ip_literal_obj.ipv4_mapped is not None
                and ip_literal_obj.ipv4_mapped.is_loopback
            )
        ))
        or (ip_literal_obj is None and _is_loopback_hostname(lowered_host))
    )

    if is_loopback_target:
        pinned_ips = _resolve_and_pin_local_loopback(
            hostname=lowered_host,
            port=port,
            ip_literal_obj=ip_literal_obj,
            allow_local=allow_local,
        )
        return PinnedEndpoint(
            normalized_url=normalized_url,
            scheme=scheme,
            hostname=lowered_host,
            port=port,
            pinned_ips=pinned_ips,
            is_local_allowed=True,
        )

    pinned_ips = _resolve_and_pin_remote_endpoint(
        hostname=lowered_host,
        port=port,
        scheme=scheme,
        ip_literal_obj=ip_literal_obj,
    )
    return PinnedEndpoint(
        normalized_url=normalized_url,
        scheme=scheme,
        hostname=lowered_host,
        port=port,
        pinned_ips=pinned_ips,
        is_local_allowed=False,
    )


def validate_custom_api_url(url: str | None, allow_local: bool | None = None) -> str:
    """
    Validate and sanitize a Base URL (Custom API, Ollama, OpenAI) with strict SSRF protection.
    Delegates to resolve_and_pin_endpoint() and returns the normalized URL string.
    """
    return resolve_and_pin_endpoint(url, allow_local=allow_local).normalized_url


def _connect_to_pinned_ips(
    pinned_ips: tuple[str, ...],
    port: int,
    timeout,
    source_address=None,
    socket_options=None,
) -> socket.socket:
    """
    Open a TCP socket directly to one of the pre-validated IP literals without calling
    socket.getaddrinfo(), eliminating DNS rebinding TOCTOU between validation and connect.
    """
    if not pinned_ips:
        raise OSError("No validated IP addresses available for connection.")

    last_err: OSError | None = None
    for ip_str in pinned_ips:
        ip_obj = ipaddress.ip_address(ip_str)
        family = socket.AF_INET6 if ip_obj.version == 6 else socket.AF_INET
        sock = None
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
            if socket_options:
                for opt in socket_options:
                    sock.setsockopt(*opt)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT and timeout is not _URLLIB3_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect((ip_str, port))
            return sock
        except OSError as err:
            last_err = err
            if sock is not None:
                sock.close()

    assert last_err is not None
    raise last_err


def _make_pinned_pool_classes(pinned: PinnedEndpoint):
    """Build HTTP/HTTPS connection and pool classes bound to a specific PinnedEndpoint."""

    class _PinnedHTTPConnection(HTTPConnection):
        def _new_conn(self) -> socket.socket:
            try:
                return _connect_to_pinned_ips(
                    pinned.pinned_ips,
                    self.port,
                    self.timeout,
                    source_address=self.source_address,
                    socket_options=self.socket_options,
                )
            except socket.timeout as e:
                raise ConnectTimeoutError(
                    self,
                    f"Connection to {self.host} timed out. (connect timeout={self.timeout})",
                ) from e
            except OSError as e:
                raise NewConnectionError(
                    self,
                    f"Failed to establish a new connection: {e}",
                ) from e

    class _PinnedHTTPSConnection(HTTPSConnection):
        def _new_conn(self) -> socket.socket:
            try:
                return _connect_to_pinned_ips(
                    pinned.pinned_ips,
                    self.port,
                    self.timeout,
                    source_address=self.source_address,
                    socket_options=self.socket_options,
                )
            except socket.timeout as e:
                raise ConnectTimeoutError(
                    self,
                    f"Connection to {self.host} timed out. (connect timeout={self.timeout})",
                ) from e
            except OSError as e:
                raise NewConnectionError(
                    self,
                    f"Failed to establish a new connection: {e}",
                ) from e

    class _PinnedHTTPConnectionPool(HTTPConnectionPool):
        ConnectionCls = _PinnedHTTPConnection

    class _PinnedHTTPSConnectionPool(HTTPSConnectionPool):
        ConnectionCls = _PinnedHTTPSConnection

    return _PinnedHTTPConnectionPool, _PinnedHTTPSConnectionPool


class _PinnedDNSHTTPAdapter(HTTPAdapter):
    """
    Requests HTTPAdapter that forces TCP connections to pre-validated IP addresses
    while keeping the original hostname for the HTTP Host header, TLS SNI, and OpenSSL
    certificate hostname verification.
    """

    def __init__(self, pinned: PinnedEndpoint, **kwargs):
        self._pinned = pinned
        kwargs["max_retries"] = 0
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        self._pool_connections = connections
        self._pool_maxsize = maxsize
        self._pool_block = block
        http_pool_cls, https_pool_cls = _make_pinned_pool_classes(self._pinned)
        pm = PoolManager(
            num_pools=connections,
            maxsize=maxsize,
            block=block,
            **pool_kwargs,
        )
        # Strictly restrict the PoolManager to the validated scheme and pinned pool class.
        if self._pinned.scheme == "https":
            pm.pool_classes_by_scheme = {"https": https_pool_cls}
        else:
            pm.pool_classes_by_scheme = {"http": http_pool_cls}
        self.poolmanager = pm

    def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
        if verify is not True and not isinstance(verify, str):
            raise ValueError("TLS certificate verification cannot be disabled for AI provider endpoints.")
        if proxies:
            raise ValueError("Proxies are not permitted for DNS-pinned AI provider endpoints.")

        parsed = urllib.parse.urlsplit(request.url)
        req_scheme = parsed.scheme.lower()
        req_host = (parsed.hostname or "").lower().strip("[]").rstrip(".")
        req_port = parsed.port if parsed.port is not None else (443 if req_scheme == "https" else 80)
        expected_host = self._pinned.hostname.lower().strip("[]").rstrip(".")

        if (
            req_scheme != self._pinned.scheme
            or req_host != expected_host
            or req_port != self._pinned.port
        ):
            raise ValueError("Outbound request target does not match the validated pinned endpoint.")

        return super().send(
            request,
            stream=stream,
            timeout=timeout,
            verify=verify,
            cert=cert,
            proxies=None,
        )


class _NoRedirectSession(requests.Session):
    """Session subclass that allows inspecting 3xx responses when allow_redirects=False
    while strictly forbidding actually following any HTTP redirect."""

    def resolve_redirects(self, resp, req, *args, yield_requests=False, **kwargs):
        if yield_requests:
            # Allow requests.Session.send() to populate resp._next without sending it.
            yield from ()
            return
        raise requests.exceptions.TooManyRedirects(
            "Redirects are not permitted for AI provider endpoints.",
            response=resp,
        )


def _create_pinned_session(pinned: PinnedEndpoint) -> requests.Session:
    """Create an isolated requests.Session pinned to a single validated endpoint."""
    session = _NoRedirectSession()
    session.trust_env = False
    session.verify = True
    adapter = _PinnedDNSHTTPAdapter(pinned)
    session.mount(f"{pinned.scheme}://", adapter)
    return session


def _pinned_request(
    method: str,
    pinned: PinnedEndpoint,
    path: str,
    **kwargs,
) -> requests.Response:
    """
    Perform an HTTP/HTTPS request strictly pinned to `pinned.pinned_ips`.
    Enforces allow_redirects=False, verify=True, and trust_env=False.
    """
    kwargs["allow_redirects"] = False
    kwargs["verify"] = True
    url = f"{pinned.normalized_url}{path}"
    with _create_pinned_session(pinned) as session:
        return session.request(method, url, **kwargs)


def scrub_secrets(text: str, secret: str | None = None) -> str:
    """
    Remove API keys, Bearer tokens, URL credentials, and sensitive credentials
    from logs and error messages.
    """
    if not text:
        return ""

    sanitized = str(text)

    # Redact explicit secret if provided
    if secret:
        s = str(secret).strip()
        if len(s) >= 4:
            sanitized = sanitized.replace(s, "[REDACTED]")

    # Redact embedded URL credentials (e.g., https://user:pass@host)
    sanitized = re.sub(
        r"://([^:\s]+):([^@\s]+)@",
        "://[REDACTED_USER]:[REDACTED_PASSWORD]@",
        sanitized
    )

    # Redact Authorization header & Bearer tokens
    sanitized = re.sub(
        r"(?i)(authorization\s*:\s*)Bearer\s+[^\s\"',]+",
        r"\1Bearer [REDACTED]",
        sanitized
    )
    sanitized = re.sub(
        r"(?i)\bBearer\s+[A-Za-z0-9_\-\.]{6,}",
        "Bearer [REDACTED]",
        sanitized
    )

    # Redact X-Session-ID headers
    sanitized = re.sub(
        r"(?i)(x-session-id\s*[:=]\s*['\"]?)[^\s\"',]+",
        r"\1[REDACTED]",
        sanitized
    )

    # Redact api-key headers and key=value pairs
    sanitized = re.sub(
        r"(?i)(?:x-api-key|api[-_]?key|auth[-_]?token|access[-_]?token|secret[-_]?key)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\.]{6,}['\"]?",
        "api_key=[REDACTED]",
        sanitized
    )

    # Redact sensitive query parameters in URLs
    sanitized = re.sub(
        r"(?i)([?&](?:api_key|key|token|secret)=)[^&\s]+",
        r"\1[REDACTED]",
        sanitized
    )

    # Redact common AI vendor key prefixes (OpenAI, Groq, OpenRouter, Anthropic, GitHub)
    sanitized = re.sub(
        r"\b(?:sk-[a-zA-Z0-9_\-\.]{8,}|gsk_[a-zA-Z0-9_\-\.]{8,}|sk-or-v1-[a-zA-Z0-9_\-\.]{8,})\b",
        "[REDACTED_API_KEY]",
        sanitized
    )

    return sanitized


def mask_api_key(key: str | None) -> str:
    """Mask API key showing only the last 4 characters."""
    if not key:
        return ""
    key_str = str(key).strip()
    if len(key_str) <= 4:
        return "••••"
    return f"••••••••{key_str[-4:]}"


def set_session_config(
    session_id: str,
    provider: str,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None
) -> dict:
    """
    Save user AI configuration in isolated memory for the current session.
    Never persists keys to disk or returns raw keys.
    Requires an already-issued, unexpired server session token.
    Thread-safe, cryptographically validated, and SSRF protected.
    """
    with _SESSION_LOCK:
        # Proactively clean up expired sessions
        cleanup_expired_sessions()

        if not session_id or not isinstance(session_id, str):
            raise ValueError("A valid server-issued session token is required to save configuration.")

        # verify_session_token ensures token is issued, unexpired, and valid.
        # Unknown or expired session IDs raise ValueError and are NEVER silently registered or revived.
        target_id = verify_session_token(session_id)

        provider_clean = (provider or "ollama").strip().lower()
        api_key_clean = api_key.strip() if api_key else None
        model_clean = model.strip() if model else None
        base_url_clean = base_url.strip() if base_url else None

        # Provider defaults and validation
        if provider_clean in ["custom", "custom_api"]:
            provider_clean = "custom"
            if not base_url_clean:
                raise ValueError("A valid Base URL starting with http:// or https:// is required for Custom API.")
            base_url_clean = validate_custom_api_url(base_url_clean)
            if not model_clean:
                raise ValueError("Model name is required for Custom API.")
        elif provider_clean in ["openai", "openai_compatible", "groq", "openrouter"]:
            if not api_key_clean:
                raise ValueError(f"API Key is required for provider '{provider}'.")

            if provider_clean == "groq":
                base_url_clean = base_url_clean or "https://api.groq.com/openai/v1"
                model_clean = model_clean or "llama-3.3-70b-versatile"
            elif provider_clean == "openrouter":
                base_url_clean = base_url_clean or "https://openrouter.ai/api/v1"
                model_clean = model_clean or "meta-llama/llama-3.3-70b-instruct"
            else:
                base_url_clean = base_url_clean or DEFAULT_OPENAI_URL
                model_clean = model_clean or DEFAULT_OPENAI_MODEL

            # Named cloud providers must NEVER use the local loopback exception
            base_url_clean = validate_custom_api_url(base_url_clean, allow_local=False)
        else:
            # Default: Ollama
            provider_clean = "ollama"
            raw_url = base_url_clean or DEFAULT_OLLAMA_URL
            base_url_clean = validate_custom_api_url(raw_url)
            model_clean = model_clean or DEFAULT_OLLAMA_MODEL

        now = time.time()
        _USER_SESSIONS[target_id] = {
            "provider": provider_clean,
            "api_key": api_key_clean,
            "model": model_clean,
            "base_url": base_url_clean.rstrip("/"),
            "created_at": now,
            "last_active": now
        }
        if target_id in _ISSUED_SESSIONS:
            _ISSUED_SESSIONS[target_id]["last_active"] = now

        return {
            "session_id": target_id,
            "provider": provider_clean,
            "model": model_clean,
            "base_url": base_url_clean.rstrip("/"),
            "has_api_key": bool(api_key_clean),
            "masked_key": mask_api_key(api_key_clean)
        }


def get_session_config(session_id: str | None, max_age_seconds: int | None = None) -> dict:
    """
    Retrieve active configuration for a session or return safe default.
    Thread-safe, lazy-purges expired sessions, and returns a deep copy.
    """
    effective_max_age = get_session_ttl() if max_age_seconds is None else max_age_seconds
    with _SESSION_LOCK:
        if session_id:
            try:
                valid_id = validate_session_id(session_id)
            except ValueError:
                valid_id = None

            if valid_id and valid_id in _USER_SESSIONS:
                session = _USER_SESSIONS[valid_id]
                now = time.time()
                # Check expiration immediately on access
                if now - session.get("last_active", now) > effective_max_age:
                    del _USER_SESSIONS[valid_id]
                    _ISSUED_SESSIONS.pop(valid_id, None)
                else:
                    session["last_active"] = now
                    if valid_id in _ISSUED_SESSIONS:
                        _ISSUED_SESSIONS[valid_id]["last_active"] = now
                    cleanup_expired_sessions()
                    return copy.deepcopy(session)

        cleanup_expired_sessions()
        # Fallback to default local Ollama
        return {
            "provider": DEFAULT_PROVIDER,
            "api_key": None,
            "model": DEFAULT_OLLAMA_MODEL,
            "base_url": DEFAULT_OLLAMA_URL.rstrip("/"),
            "created_at": time.time(),
            "last_active": time.time()
        }


def clear_session_config(session_id: str) -> bool:
    """Wipe credentials and configuration for a session immediately and invalidate session."""
    with _SESSION_LOCK:
        cleanup_expired_sessions()
        try:
            valid_id = validate_session_id(session_id)
        except ValueError:
            return False

        cleared_user = _USER_SESSIONS.pop(valid_id, None) is not None
        cleared_issued = _ISSUED_SESSIONS.pop(valid_id, None) is not None
        return cleared_user or cleared_issued


def cleanup_expired_sessions(max_age_seconds: int | None = None) -> int:
    """Purge sessions inactive for longer than their TTL or max_age_seconds. Thread-safe."""
    effective_max_age = get_session_ttl() if max_age_seconds is None else max_age_seconds
    with _SESSION_LOCK:
        now = time.time()
        purged_ids: set[str] = set()

        expired_user = [
            s_id for s_id, s in list(_USER_SESSIONS.items())
            if now - s.get("last_active", now) > effective_max_age
        ]
        for s_id in expired_user:
            _USER_SESSIONS.pop(s_id, None)
            _ISSUED_SESSIONS.pop(s_id, None)
            purged_ids.add(s_id)

        expired_issued = [
            s_id for s_id, s in list(_ISSUED_SESSIONS.items())
            if now - s.get("last_active", now) > s.get("ttl", effective_max_age)
        ]
        for s_id in expired_issued:
            _ISSUED_SESSIONS.pop(s_id, None)
            _USER_SESSIONS.pop(s_id, None)
            purged_ids.add(s_id)

        return len(purged_ids)


def clear_all_sessions() -> int:
    """Clear all user sessions, issued session tokens, and rate limits (used for test isolation). Thread-safe."""
    with _SESSION_LOCK:
        count = len(_USER_SESSIONS) + len(_ISSUED_SESSIONS)
        _USER_SESSIONS.clear()
        _ISSUED_SESSIONS.clear()
        reset_connection_test_rate_limits()
        return count


def _sanitize_provider_error(message: str, secret: str | None = None) -> str:
    """Scrub secrets and ensure safe client-facing provider error text."""
    return scrub_secrets(str(message), secret=secret)


def verify_provider_connection(
    provider: str,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None
) -> dict:
    """
    Test connection to selected AI provider without exposing keys, internal IPs,
    DNS details, filesystem paths, or raw provider URLs in error messages.
    Enforces SSRF validation, DNS pinning, disallows redirects, and sets connect/read timeouts.
    Never returns raw upstream response bodies (res.text) or exception strings.
    """
    prov = (provider or "ollama").strip().lower()
    key = api_key.strip() if api_key else None
    target_model = model.strip() if model else None

    if prov in ["custom", "custom_api"]:
        if not target_model:
            return {
                "success": False,
                "detail": "Model name is required for Custom API."
            }
        try:
            pinned = resolve_and_pin_endpoint(base_url)
        except ValueError as e:
            return {
                "success": False,
                "detail": _sanitize_provider_error(e, key)
            }

        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        # 1. Try GET /models first using pinned IP
        try:
            res = _pinned_request(
                "GET",
                pinned,
                "/models",
                headers=headers,
                timeout=(5, 10)
            )
            if 300 <= res.status_code < 400 or getattr(res, "is_redirect", False):
                return {
                    "success": False,
                    "detail": "Redirects are not permitted for AI provider endpoints."
                }
            if res.status_code == 200:
                return {
                    "success": True,
                    "message": "Successfully connected to Custom API provider."
                }
            elif res.status_code == 401:
                return {
                    "success": False,
                    "detail": "Authentication failed with Custom API: Invalid API key."
                }
            elif res.status_code == 404:
                # Many custom OpenAI-compatible proxies omit /models. Fallback probe /chat/completions
                # reusing the same validated pinned endpoint (no second DNS resolution).
                try:
                    chat_res = _pinned_request(
                        "POST",
                        pinned,
                        "/chat/completions",
                        json={
                            "model": target_model,
                            "messages": [{"role": "user", "content": "ping"}],
                            "max_tokens": 1
                        },
                        headers=headers,
                        timeout=(5, 10)
                    )
                    if 300 <= chat_res.status_code < 400 or getattr(chat_res, "is_redirect", False):
                        return {
                            "success": False,
                            "detail": "Redirects are not permitted for AI provider endpoints."
                        }
                    if chat_res.status_code in [200, 400]:
                        return {
                            "success": True,
                            "message": "Successfully connected to Custom API provider."
                        }
                    elif chat_res.status_code == 401:
                        return {
                            "success": False,
                            "detail": "Authentication failed with Custom API: Invalid API key."
                        }
                    else:
                        return {
                            "success": False,
                            "detail": f"Custom API returned HTTP status {chat_res.status_code}."
                        }
                except requests.exceptions.Timeout:
                    return {
                        "success": False,
                        "detail": "Connection timed out while reaching Custom API endpoint."
                    }
                except requests.exceptions.RequestException:
                    return {
                        "success": False,
                        "detail": "Models endpoint not found and chat probe failed for Custom API."
                    }
            else:
                return {
                    "success": False,
                    "detail": f"Custom API returned HTTP status {res.status_code}."
                }
        except requests.exceptions.Timeout:
            return {
                "success": False,
                "detail": "Connection timed out while reaching Custom API endpoint."
            }
        except requests.exceptions.RequestException:
            return {
                "success": False,
                "detail": "Could not reach Custom API endpoint."
            }

    elif prov in ["openai", "openai_compatible", "groq", "openrouter"]:
        if not key:
            return {
                "success": False,
                "detail": "API key is required for cloud AI providers. Please enter your personal API key."
            }

        if prov == "groq":
            raw_url = base_url.strip() if base_url else "https://api.groq.com/openai/v1"
            target_model = target_model or "llama-3.3-70b-versatile"
        elif prov == "openrouter":
            raw_url = base_url.strip() if base_url else "https://openrouter.ai/api/v1"
            target_model = target_model or "meta-llama/llama-3.3-70b-instruct"
        else:
            raw_url = base_url.strip() if base_url else DEFAULT_OPENAI_URL
            target_model = target_model or DEFAULT_OPENAI_MODEL

        try:
            # Named cloud providers must NEVER use the local loopback exception
            pinned = resolve_and_pin_endpoint(raw_url, allow_local=False)
        except ValueError as e:
            return {
                "success": False,
                "detail": _sanitize_provider_error(e, key)
            }

        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"
        }

        provider_labels = {
            "groq": "Groq",
            "openrouter": "OpenRouter",
        }
        provider_label = provider_labels.get(prov, "OpenAI-compatible")

        try:
            res = _pinned_request(
                "GET",
                pinned,
                "/models",
                headers=headers,
                timeout=(5, 10)
            )
            if 300 <= res.status_code < 400 or getattr(res, "is_redirect", False):
                return {
                    "success": False,
                    "detail": "Redirects are not permitted for AI provider endpoints."
                }
            if res.status_code == 200:
                return {
                    "success": True,
                    "message": f"Successfully connected to {provider_label} provider."
                }
            elif res.status_code == 401:
                return {
                    "success": False,
                    "detail": "Authentication failed: Invalid API key. Please check your credentials."
                }
            elif res.status_code == 404:
                return {
                    "success": False,
                    "detail": "Models endpoint not found. Please verify the Base URL."
                }
            else:
                return {
                    "success": False,
                    "detail": f"Provider returned HTTP status {res.status_code}."
                }
        except requests.exceptions.Timeout:
            return {
                "success": False,
                "detail": "Connection timed out while reaching provider endpoint."
            }
        except requests.exceptions.RequestException:
            return {
                "success": False,
                "detail": "Connection error while reaching AI provider endpoint."
            }

    else:
        # Ollama check with strict Base URL SSRF validation, DNS pinning, timeouts, and redirect protection
        raw_url = (base_url.strip() if base_url else DEFAULT_OLLAMA_URL).rstrip("/")
        try:
            pinned = resolve_and_pin_endpoint(raw_url)
        except ValueError as e:
            return {
                "success": False,
                "detail": _sanitize_provider_error(e, key)
            }

        target_model = target_model or DEFAULT_OLLAMA_MODEL

        try:
            res = _pinned_request("GET", pinned, "/api/tags", timeout=(5, 10))
            if 300 <= res.status_code < 400 or getattr(res, "is_redirect", False):
                return {
                    "success": False,
                    "detail": "Redirects are not permitted for AI provider endpoints."
                }
            if res.status_code == 200:
                return {
                    "success": True,
                    "message": "Successfully connected to Ollama."
                }
            return {
                "success": False,
                "detail": f"Ollama service returned HTTP status {res.status_code}."
            }
        except requests.exceptions.Timeout:
            return {
                "success": False,
                "detail": "Connection timed out while reaching Ollama endpoint."
            }
        except requests.exceptions.RequestException:
            return {
                "success": False,
                "detail": "Could not reach Ollama endpoint."
            }


def chat_completion(
    messages: list[dict],
    tools: list[dict] | None = None,
    format_json: bool = False,
    temperature: float = 0.0,
    session_config: dict | None = None,
    timeout: int = 120
) -> dict:
    """
    Unified chat completion interface supporting both local Ollama and OpenAI-compatible providers.
    Normalizes response message structure and tool calls.
    SSRF validation, redirect protection, and secret scrubbing applied.
    """
    cfg = session_config or get_session_config(None)
    provider = (cfg.get("provider") or "ollama").strip().lower()
    model = cfg.get("model", DEFAULT_OLLAMA_MODEL)
    base_url = cfg.get("base_url", DEFAULT_OLLAMA_URL).rstrip("/")
    api_key = cfg.get("api_key")

    # 1. OpenAI-Compatible Execution (OpenAI, Groq, OpenRouter, Custom API)
    if provider in ["openai", "openai_compatible", "groq", "openrouter", "custom", "custom_api"]:
        is_custom = provider in ["custom", "custom_api"]
        if not is_custom and not api_key:
            raise ValueError(
                "No API key provided. Please configure your personal API key in Settings -> AI Provider."
            )

        # Named cloud providers must NEVER use the local loopback exception;
        # Custom API honors ALLOW_LOCAL_CUSTOM_API explicitly.
        try:
            pinned = resolve_and_pin_endpoint(base_url, allow_local=None if is_custom else False)
        except ValueError as e:
            raise ValueError(f"Invalid API Base URL: {e}")

        headers = {
            "Content-Type": "application/json"
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature
        }

        if tools:
            payload["tools"] = tools

        if format_json:
            payload["response_format"] = {"type": "json_object"}

        try:
            response = _pinned_request(
                "POST",
                pinned,
                "/chat/completions",
                json=payload,
                headers=headers,
                timeout=(5, timeout)
            )
            if 300 <= response.status_code < 400 or getattr(response, "is_redirect", False):
                raise RuntimeError("Redirects are not permitted for AI provider endpoints.")

            if response.status_code == 401:
                raise RuntimeError(
                    "Authentication failed with AI provider: Invalid API key. Please update your credentials in Settings."
                )
            if response.status_code == 404:
                raise RuntimeError(
                    f"Model '{model}' or provider endpoint was not found. Please verify model name and Base URL."
                )
            response.raise_for_status()

            data = response.json()
            choice = data["choices"][0]["message"]

            # Normalize tool calls: parse string arguments into dict if needed
            raw_tools = choice.get("tool_calls")
            norm_tools = None
            if raw_tools:
                norm_tools = []
                for tc in raw_tools:
                    fn = tc.get("function", {})
                    fn_name = fn.get("name")
                    fn_args = fn.get("arguments", {})
                    if isinstance(fn_args, str):
                        try:
                            fn_args = json.loads(fn_args)
                        except Exception:
                            pass
                    norm_tools.append({
                        "id": tc.get("id"),
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": fn_args
                        }
                    })
            elif choice.get("function_call"):
                fc = choice["function_call"]
                fn_name = fc.get("name")
                fn_args = fc.get("arguments", {})
                if isinstance(fn_args, str):
                    try:
                        fn_args = json.loads(fn_args)
                    except Exception:
                        pass
                norm_tools = [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": fn_args
                    }
                }]

            return {
                "role": "assistant",
                "content": choice.get("content"),
                "tool_calls": norm_tools
            }

        except requests.exceptions.Timeout:
            raise RuntimeError(f"Connection timed out while communicating with AI provider ({provider}).")

        except requests.exceptions.HTTPError as e:
            status_code = getattr(getattr(e, "response", None), "status_code", None)
            if status_code:
                raise RuntimeError(f"AI provider ({provider}) returned HTTP status {status_code}.")
            raise RuntimeError(f"Could not communicate with AI provider ({provider}).")

        except requests.exceptions.RequestException:
            raise RuntimeError(f"Could not communicate with AI provider ({provider}).")

    # 2. Local Ollama Execution
    else:
        try:
            pinned = resolve_and_pin_endpoint(base_url)
        except ValueError as e:
            raise RuntimeError(f"Invalid Ollama Base URL: {e}")

        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature
            }
        }

        if tools:
            payload["tools"] = tools

        if format_json:
            payload["format"] = "json"

        try:
            response = _pinned_request(
                "POST",
                pinned,
                "/api/chat",
                json=payload,
                timeout=(5, timeout)
            )
            if 300 <= response.status_code < 400 or getattr(response, "is_redirect", False):
                raise RuntimeError("Redirects are not permitted for AI provider endpoints.")

            response.raise_for_status()
            msg = response.json()["message"]

            # Normalize arguments if string
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            fn["arguments"] = json.loads(args)
                        except Exception:
                            pass

            return msg

        except requests.exceptions.Timeout:
            raise RuntimeError("Connection timed out while communicating with Ollama.")

        except requests.exceptions.HTTPError as e:
            status_code = getattr(getattr(e, "response", None), "status_code", None)
            if status_code:
                raise RuntimeError(f"Ollama returned HTTP status {status_code}.")
            raise RuntimeError("Could not communicate with Ollama.")

        except requests.exceptions.RequestException:
            raise RuntimeError("Could not communicate with Ollama.")

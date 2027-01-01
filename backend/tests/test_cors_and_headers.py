import io
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.llm_client import issue_session_token
from app.main import (
    ALLOWED_CORS_HEADERS,
    ALLOWED_CORS_METHODS,
    DEFAULT_CORS_ORIGINS,
    app,
    parse_and_validate_cors_origins,
)


# --------------------------------------------------
# CORS Origin Parsing & Startup Validation Tests
# --------------------------------------------------


def test_parse_cors_defaults_in_development():
    origins = parse_and_validate_cors_origins(
        raw_origins="",
        is_production=False,
        allow_localhost_http=False,
    )
    assert origins == DEFAULT_CORS_ORIGINS
    assert "http://localhost:5173" in origins
    assert "http://127.0.0.1:5173" in origins
    assert "http://localhost:3000" in origins
    assert "http://127.0.0.1:3000" in origins


def test_parse_cors_production_accepts_explicit_https_origins():
    origins = parse_and_validate_cors_origins(
        raw_origins="https://app.insightforge.example, https://staging.insightforge.example/",
        is_production=True,
        allow_localhost_http=False,
    )
    assert origins == [
        "https://app.insightforge.example",
        "https://staging.insightforge.example",
    ]


def test_parse_cors_production_deduplicates_origins():
    origins = parse_and_validate_cors_origins(
        raw_origins="https://app.example.com, https://app.example.com/",
        is_production=True,
        allow_localhost_http=False,
    )
    assert origins == ["https://app.example.com"]


def test_parse_cors_production_rejects_missing_or_empty_origins():
    with pytest.raises(ValueError, match="CORS_ORIGINS must be explicitly configured"):
        parse_and_validate_cors_origins(
            raw_origins="",
            is_production=True,
            allow_localhost_http=False,
        )

    with pytest.raises(ValueError, match="CORS_ORIGINS must be explicitly configured"):
        parse_and_validate_cors_origins(
            raw_origins="   ",
            is_production=True,
            allow_localhost_http=False,
        )


def test_parse_cors_rejects_wildcard_origins():
    for bad in ("*", "https://*.example.com", "http://localhost:*"):
        with pytest.raises(ValueError, match="Wildcard"):
            parse_and_validate_cors_origins(
                raw_origins=bad,
                is_production=True,
                allow_localhost_http=False,
            )
        with pytest.raises(ValueError, match="Wildcard"):
            parse_and_validate_cors_origins(
                raw_origins=bad,
                is_production=False,
                allow_localhost_http=True,
            )


def test_parse_cors_production_rejects_insecure_http_origins():
    for bad in (
        "http://app.example.com",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://[::1]:5173",
    ):
        with pytest.raises(ValueError, match="Insecure HTTP CORS origin"):
            parse_and_validate_cors_origins(
                raw_origins=bad,
                is_production=True,
                allow_localhost_http=False,
            )


def test_parse_cors_production_allows_localhost_http_only_when_opted_in():
    origins = parse_and_validate_cors_origins(
        raw_origins="https://app.example.com, http://localhost:5173, http://127.0.0.1:3000, http://[::1]:5173",
        is_production=True,
        allow_localhost_http=True,
    )
    assert origins == [
        "https://app.example.com",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://[::1]:5173",
    ]

    # Non-localhost HTTP must still be rejected even when allow_localhost_http=True
    with pytest.raises(ValueError, match="Insecure HTTP CORS origin"):
        parse_and_validate_cors_origins(
            raw_origins="http://app.example.com",
            is_production=True,
            allow_localhost_http=True,
        )


def test_parse_cors_rejects_malformed_origins():
    cases = [
        ("ftp://app.example.com", "Unsupported CORS origin scheme"),
        ("javascript:alert(1)", "Unsupported CORS origin scheme"),
        ("https://user:pass@app.example.com", "embedded credentials"),
        ("https://", "missing a valid host"),
        ("https://app.example.com/path", "only scheme, host, and optional port"),
        ("https://app.example.com?foo=bar", "only scheme, host, and optional port"),
        ("https://app.example.com#section", "only scheme, host, and optional port"),
        (",,,", "at least one valid origin"),
    ]
    for raw, pattern in cases:
        with pytest.raises(ValueError, match=pattern):
            parse_and_validate_cors_origins(
                raw_origins=raw,
                is_production=False,
                allow_localhost_http=False,
            )


def test_parse_cors_reads_env_vars(monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_ENV", "production")
    monkeypatch.setenv("CORS_ALLOW_LOCALHOST_HTTP", "false")
    monkeypatch.setenv("CORS_ORIGINS", "https://prod.insightforge.example")
    assert parse_and_validate_cors_origins() == ["https://prod.insightforge.example"]

    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="Wildcard"):
        parse_and_validate_cors_origins()


# --------------------------------------------------
# CORSMiddleware Preflight & Policy Tests
# --------------------------------------------------


def test_cors_allows_local_dev_origins_and_disables_credentials():
    client = TestClient(app)
    for origin in DEFAULT_CORS_ORIGINS:
        resp = client.options(
            "/health",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == origin
        assert resp.headers.get("access-control-allow-credentials") != "true"

    # Actual response exposes Content-Disposition and X-Request-ID
    get_resp = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert get_resp.status_code == 200
    assert get_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert get_resp.headers.get("access-control-allow-credentials") != "true"
    exposed = get_resp.headers.get("access-control-expose-headers", "")
    assert "Content-Disposition" in exposed
    assert "X-Request-ID" in exposed


def test_cors_rejects_disallowed_origin():
    client = TestClient(app)
    resp = client.options(
        "/health",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert resp.status_code == 400
    assert resp.headers.get("access-control-allow-origin") is None


def test_cors_allowed_and_rejected_methods():
    client = TestClient(app)
    for method in ALLOWED_CORS_METHODS:
        resp = client.options(
            "/config/current",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": method,
            },
        )
        assert resp.status_code == 200
        allowed = [
            m.strip().upper()
            for m in resp.headers.get("access-control-allow-methods", "").split(",")
        ]
        assert method in allowed

    for method in ("DELETE", "PUT", "PATCH"):
        resp = client.options(
            "/config/current",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": method,
            },
        )
        assert resp.status_code == 400
        assert "Disallowed CORS method" in resp.text


def test_cors_allowed_and_rejected_headers():
    client = TestClient(app)
    for header in ALLOWED_CORS_HEADERS:
        resp = client.options(
            "/config/current",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": header,
            },
        )
        assert resp.status_code == 200

    resp = client.options(
        "/config/current",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "X-Custom-Disallowed",
        },
    )
    assert resp.status_code == 400
    assert "Disallowed CORS headers" in resp.text


# --------------------------------------------------
# Session Query Parameter Removal Tests
# --------------------------------------------------


def test_config_current_rejects_session_id_query_parameter():
    client = TestClient(app)
    token = issue_session_token()

    resp = client.get(f"/config/current?session_id={token}")
    assert resp.status_code == 400
    assert "query parameter" in resp.json()["detail"].lower()
    assert token not in resp.text

    # Even if header is also supplied, query parameter must still be rejected
    resp_both = client.get(
        f"/config/current?session_id={token}",
        headers={"X-Session-ID": token},
    )
    assert resp_both.status_code == 400
    assert token not in resp_both.text

    # Header-only succeeds
    resp_ok = client.get("/config/current", headers={"X-Session-ID": token})
    assert resp_ok.status_code == 200
    assert resp_ok.json()["session_id"] == token


# --------------------------------------------------
# Global Security Headers Tests
# --------------------------------------------------


def test_security_headers_on_normal_and_error_responses(monkeypatch):
    client = TestClient(app)

    # Normal response (non-sensitive)
    ok = client.get("/health")
    assert ok.status_code == 200
    assert ok.headers.get("x-content-type-options") == "nosniff"
    assert ok.headers.get("referrer-policy") == "no-referrer"
    assert ok.headers.get("x-request-id")

    # Normal sensitive response (/config/current)
    token = issue_session_token()
    cfg_ok = client.get("/config/current", headers={"X-Session-ID": token})
    assert cfg_ok.status_code == 200
    assert cfg_ok.headers.get("x-content-type-options") == "nosniff"
    assert cfg_ok.headers.get("referrer-policy") == "no-referrer"
    assert cfg_ok.headers.get("cache-control") == "no-store"
    assert cfg_ok.headers.get("x-request-id")

    # Error 400 on sensitive endpoint
    cfg_err = client.get("/config/current?session_id=abc")
    assert cfg_err.status_code == 400
    assert cfg_err.headers.get("x-content-type-options") == "nosniff"
    assert cfg_err.headers.get("referrer-policy") == "no-referrer"
    assert cfg_err.headers.get("cache-control") == "no-store"

    # Error 401 on sensitive download endpoint
    dl_err = client.get("/clean/download/nonexistent-id")
    assert dl_err.status_code == 401
    assert dl_err.headers.get("x-content-type-options") == "nosniff"
    assert dl_err.headers.get("referrer-policy") == "no-referrer"
    assert dl_err.headers.get("cache-control") == "no-store"

    # Error 404 on sensitive download endpoint with valid session
    dl_404 = client.get(
        "/clean/download/00000000-0000-0000-0000-000000000000",
        headers={"X-Session-ID": token},
    )
    assert dl_404.status_code == 404
    assert dl_404.headers.get("x-content-type-options") == "nosniff"
    assert dl_404.headers.get("referrer-policy") == "no-referrer"
    assert dl_404.headers.get("cache-control") == "no-store"

    # Error 500 via unexpected exception
    def boom(_df):
        raise RuntimeError("internal boom detail")

    monkeypatch.setattr(main_module, "inspect_dataset", boom)
    csv_bytes = b"Name,Age\nAlice,30\n"
    err_500 = client.post(
        "/inspect",
        headers={"X-Session-ID": token},
        files={"file": ("data.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert err_500.status_code == 500
    assert err_500.headers.get("x-content-type-options") == "nosniff"
    assert err_500.headers.get("referrer-policy") == "no-referrer"
    assert err_500.headers.get("x-request-id") == err_500.json()["request_id"]
    assert "internal boom detail" not in err_500.text


def test_session_export_and_download_flow_preserves_security_headers():
    client = TestClient(app)

    sess_resp = client.post("/config/session")
    assert sess_resp.status_code == 200
    assert sess_resp.headers.get("cache-control") == "no-store"
    assert sess_resp.headers.get("x-content-type-options") == "nosniff"
    assert sess_resp.headers.get("referrer-policy") == "no-referrer"
    token = sess_resp.json()["session_id"]

    csv_data = "Name,Age\nAlice,25\nBob,30\n"
    clean_resp = client.post(
        "/clean",
        headers={"X-Session-ID": token},
        files={"file": ("sample.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")},
    )
    assert clean_resp.status_code == 200
    assert clean_resp.headers.get("x-content-type-options") == "nosniff"
    assert clean_resp.headers.get("referrer-policy") == "no-referrer"
    download_id = clean_resp.json()["download_id"]

    dl_resp = client.get(
        f"/clean/download/{download_id}",
        headers={"X-Session-ID": token},
    )
    assert dl_resp.status_code == 200
    assert dl_resp.headers.get("cache-control") == "no-store"
    assert dl_resp.headers.get("x-content-type-options") == "nosniff"
    assert dl_resp.headers.get("referrer-policy") == "no-referrer"
    assert "attachment" in dl_resp.headers.get("content-disposition", "")

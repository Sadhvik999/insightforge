import logging
import socket
import requests
from fastapi.testclient import TestClient

from app.llm_client import SessionCapacityError, issue_session_token
from app.main import GENERIC_INTERNAL_ERROR_MESSAGE, app


client = TestClient(app)


# --------------------------------------------------------------------------
# 1. Malformed input / validation errors never reflect secrets
# --------------------------------------------------------------------------


def test_malformed_json_and_wrong_types_do_not_reflect_secrets():
    api_key = "sk-malformed-payload-secret-9999"
    session_token = "sess-malformed-secret-token-8888"

    # Malformed JSON body containing sensitive strings
    raw_bad = f'{{"provider": "custom", "api_key": "{api_key}", "session_id": "{session_token}", bad}}'
    res_json = client.post(
        "/config/test",
        content=raw_bad,
        headers={"Content-Type": "application/json", "X-Session-ID": session_token},
    )
    assert res_json.status_code == 422
    body = res_json.json()
    assert body["request_id"]
    assert res_json.headers.get("X-Request-ID") == body["request_id"]
    assert api_key not in res_json.text
    assert session_token not in res_json.text

    # Wrong field type alongside secret fields on /config/save
    res_type = client.post(
        "/config/save",
        json={"provider": 12345, "api_key": api_key, "session_id": session_token},
    )
    assert res_type.status_code == 422
    assert api_key not in res_type.text
    assert session_token not in res_type.text
    assert "12345" not in res_type.text

    # Reserved session_id error does not echo the caller's token
    res_reserved = client.get("/config/current", headers={"X-Session-ID": "administrator"})
    assert res_reserved.status_code == 401
    assert "administrator" not in res_reserved.json()["detail"].lower()


# --------------------------------------------------------------------------
# 2. Invalid provider URLs never leak IPs, DNS details, paths, or credentials
# --------------------------------------------------------------------------


def test_invalid_provider_urls_sanitize_ips_dns_and_paths(monkeypatch):
    token = issue_session_token()
    api_key = "sk-url-error-secret-7777"

    # Embedded credentials
    r_creds = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "custom",
            "base_url": f"https://admin:{api_key}@api.example.com/v1",
            "model": "m",
            "api_key": api_key,
        },
    )
    assert r_creds.status_code == 400
    assert api_key not in r_creds.text
    assert "admin" not in r_creds.text

    # Unsupported scheme with local filesystem path
    r_file = client.post(
        "/config/save",
        headers={"X-Session-ID": token},
        json={
            "provider": "custom",
            "base_url": "file:///etc/passwd",
            "model": "m",
        },
    )
    assert r_file.status_code == 400
    assert "/etc/passwd" not in r_file.text
    assert "file://" not in r_file.text

    # Private literal IP not echoed back
    r_priv = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "custom",
            "base_url": "https://10.42.99.7/v1",
            "model": "m",
            "api_key": api_key,
        },
    )
    assert r_priv.status_code == 400
    assert "10.42.99.7" not in r_priv.text
    assert api_key not in r_priv.text

    # Metadata hostname not echoed back
    r_meta = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "ollama",
            "base_url": "http://metadata.google.internal/computeMetadata/v1",
            "model": "qwen2.5:1.5b",
        },
    )
    assert r_meta.status_code == 400
    assert "metadata.google.internal" not in r_meta.text

    # DNS failure must not expose OS resolver errors, paths, or hostnames
    def fail_dns(host, port, **kwargs):
        raise socket.gaierror(8, "internal resolver failure /etc/resolv.conf")

    monkeypatch.setattr(socket, "getaddrinfo", fail_dns)
    r_dns = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "custom",
            "base_url": "https://secret-internal.corp/v1",
            "model": "m",
            "api_key": api_key,
        },
    )
    assert r_dns.status_code == 400
    assert "secret-internal.corp" not in r_dns.text
    assert "/etc/resolv.conf" not in r_dns.text
    assert "internal resolver failure" not in r_dns.text

    # DNS resolving to private IP must not expose resolved IP or hostname
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.20.30.40", port))],
    )
    r_dns_priv = client.post(
        "/config/save",
        headers={"X-Session-ID": token},
        json={
            "provider": "custom",
            "base_url": "https://internal-db.corp/v1",
            "model": "m",
            "api_key": api_key,
        },
    )
    assert r_dns_priv.status_code == 400
    assert "10.20.30.40" not in r_dns_priv.text
    assert "internal-db.corp" not in r_dns_priv.text


# --------------------------------------------------------------------------
# 3. Provider network failures never leak secrets, IPs, paths, or raw URLs
# --------------------------------------------------------------------------


def test_provider_failures_do_not_leak_secrets_ips_paths_or_query_urls(monkeypatch):
    token = issue_session_token()
    api_key = "sk-provider-leak-check-123456"
    url_secret = "sk-query-secret-654321"
    leaking_exc_msg = (
        f"HTTPSConnectionPool(host='10.9.8.7', port=443): "
        f"Authorization: Bearer {api_key} /etc/ssl/private.key ?api_key={url_secret}"
    )

    def fail_conn(self, method, url, **kwargs):
        raise requests.exceptions.ConnectionError(leaking_exc_msg)

    monkeypatch.setattr("requests.Session.request", fail_conn)

    # Custom API /models failure (using clean URL without query string so request runs)
    r_custom = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "custom",
            "base_url": "https://93.184.216.34/tenant-secret/v1",
            "model": "m",
            "api_key": api_key,
        },
    )
    assert r_custom.status_code == 400
    for forbidden in (api_key, url_secret, "tenant-secret", "10.9.8.7", "/etc/ssl/private.key", "Authorization", "93.184.216.34"):
        assert forbidden not in r_custom.text

    # Custom API /models 404 -> probe /chat/completions failure
    class Resp404:
        status_code = 404
        is_redirect = False

    def fail_on_probe(self, method, url, **kwargs):
        if method == "GET":
            return Resp404()
        raise requests.exceptions.ConnectionError(leaking_exc_msg)

    monkeypatch.setattr("requests.Session.request", fail_on_probe)
    r_probe = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "custom",
            "base_url": "https://93.184.216.34/tenant-secret/v1",
            "model": "m",
            "api_key": api_key,
        },
    )
    assert r_probe.status_code == 400
    for forbidden in (api_key, url_secret, "tenant-secret", "10.9.8.7", "/etc/ssl/private.key", "93.184.216.34"):
        assert forbidden not in r_probe.text

    # Cloud provider failure
    monkeypatch.setattr("requests.Session.request", fail_conn)
    r_cloud = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "openai_compatible",
            "base_url": "https://93.184.216.34/tenant-secret/v1",
            "model": "gpt-4o-mini",
            "api_key": api_key,
        },
    )
    assert r_cloud.status_code == 400
    for forbidden in (api_key, url_secret, "tenant-secret", "10.9.8.7", "/etc/ssl/private.key", "93.184.216.34"):
        assert forbidden not in r_cloud.text

    # Ollama failure
    r_ollama = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434/tenant-secret",
            "model": "qwen2.5:1.5b",
        },
    )
    assert r_ollama.status_code == 400
    for forbidden in (api_key, url_secret, "tenant-secret", "10.9.8.7", "/etc/ssl/private.key", "127.0.0.1"):
        assert forbidden not in r_ollama.text


# --------------------------------------------------------------------------
# 4. Unexpected exceptions on config endpoints return generic 500 + request_id
# --------------------------------------------------------------------------


def test_config_endpoints_unexpected_exceptions_return_safe_500_and_scrub_logs(monkeypatch, caplog):
    api_key = "custom-config-boom-secret-4321"
    token = issue_session_token()

    def boom(*args, **kwargs):
        raise RuntimeError(
            f"boom /srv/keys/master.pem Authorization: Bearer {api_key} X-Session-ID: {token} 10.0.0.99"
        )

    with caplog.at_level(logging.ERROR, logger="insightforge.api"):
        # POST /config/session -> 500
        monkeypatch.setattr("app.main.issue_session_token", boom)
        r_sess = client.post("/config/session")
        assert r_sess.status_code == 500
        assert r_sess.json()["detail"] == GENERIC_INTERNAL_ERROR_MESSAGE
        assert r_sess.headers.get("X-Request-ID") == r_sess.json()["request_id"]
        assert "/srv/keys/master.pem" not in r_sess.text

        # POST /config/test -> 500
        monkeypatch.setattr("app.main.verify_provider_connection", boom)
        r_test = client.post(
            "/config/test",
            headers={"X-Session-ID": token},
            json={
                "provider": "custom",
                "base_url": "https://93.184.216.34/v1",
                "model": "m",
                "api_key": api_key,
            },
        )
        assert r_test.status_code == 500
        assert r_test.json()["detail"] == GENERIC_INTERNAL_ERROR_MESSAGE
        assert r_test.headers.get("X-Request-ID") == r_test.json()["request_id"]

        # POST /config/save -> 500
        monkeypatch.setattr("app.main.set_session_config", boom)
        r_save = client.post(
            "/config/save",
            headers={"X-Session-ID": token},
            json={
                "provider": "custom",
                "base_url": "https://93.184.216.34/v1",
                "model": "m",
                "api_key": api_key,
            },
        )
        assert r_save.status_code == 500
        assert r_save.json()["detail"] == GENERIC_INTERNAL_ERROR_MESSAGE
        assert r_save.headers.get("X-Request-ID") == r_save.json()["request_id"]

        # GET /config/current -> 500
        monkeypatch.setattr("app.main.get_session_config", boom)
        r_curr = client.get("/config/current", headers={"X-Session-ID": token})
        assert r_curr.status_code == 500
        assert r_curr.json()["detail"] == GENERIC_INTERNAL_ERROR_MESSAGE
        assert r_curr.headers.get("X-Request-ID") == r_curr.json()["request_id"]

        # POST /config/clear -> 500
        monkeypatch.setattr("app.main.clear_session_config", boom)
        r_clear = client.post("/config/clear", headers={"X-Session-ID": token})
        assert r_clear.status_code == 500
        assert r_clear.json()["detail"] == GENERIC_INTERNAL_ERROR_MESSAGE
        assert r_clear.headers.get("X-Request-ID") == r_clear.json()["request_id"]

    # Responses & server logs must never leak raw API keys or session tokens
    for resp in (r_sess, r_test, r_save, r_curr, r_clear):
        assert api_key not in resp.text
        assert token not in resp.text
        assert "10.0.0.99" not in resp.text
        assert "/srv/keys/master.pem" not in resp.text
        assert "Traceback" not in resp.text

    assert api_key not in caplog.text
    assert token not in caplog.text


def test_config_session_preserves_503_on_capacity_error(monkeypatch):
    def full():
        raise SessionCapacityError("Server session capacity reached. Please try again later.")

    monkeypatch.setattr("app.main.issue_session_token", full)
    res = client.post("/config/session")
    assert res.status_code == 503
    assert "capacity" in res.json()["detail"].lower()


# --------------------------------------------------------------------------
# 5. Successful BYOK connection responses omit URLs, paths, queries, IPs, creds
# --------------------------------------------------------------------------


def test_successful_connection_messages_omit_sensitive_url_details(monkeypatch):
    token = issue_session_token()
    api_key = "sk-success-secret-key-987654"
    query_token = "tok-sensitive-query-112233"
    sensitive_path = "/tenant-alpha-secret/v1"

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
    )

    class Resp200:
        status_code = 200
        is_redirect = False

    class Resp404:
        status_code = 404
        is_redirect = False

    def assert_no_url_leak(resp, expected_message):
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["message"] == expected_message
        for forbidden in (
            api_key,
            query_token,
            sensitive_path,
            "tenant-alpha-secret",
            "api.secret-tenant.example",
            "93.184.216.34",
            "127.0.0.1",
            "11434",
            "user-cred",
            "pass-cred",
        ):
            assert forbidden not in resp.text

    # 1. URL containing embedded credentials is still rejected safely
    r_creds = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "custom",
            "base_url": f"https://user-cred:pass-cred@api.secret-tenant.example{sensitive_path}?token={query_token}",
            "model": "m",
            "api_key": api_key,
        },
    )
    assert r_creds.status_code == 400
    for forbidden in ("user-cred", "pass-cred", query_token, sensitive_path, api_key):
        assert forbidden not in r_creds.text

    # 2. Custom API GET /models success omits URL/path/hostname/IP
    monkeypatch.setattr("requests.Session.request", lambda *args, **kwargs: Resp200())
    r_custom = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "custom",
            "base_url": f"https://api.secret-tenant.example{sensitive_path}",
            "model": "custom-model-1",
            "api_key": api_key,
        },
    )
    assert_no_url_leak(r_custom, "Successfully connected to Custom API provider.")

    # 3. Custom API /models 404 -> POST /chat/completions fallback success omits URL details
    monkeypatch.setattr(
        "requests.Session.request",
        lambda self, method, *args, **kwargs: Resp404() if method == "GET" else Resp200(),
    )
    r_fallback = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "custom",
            "base_url": f"https://api.secret-tenant.example{sensitive_path}",
            "model": "custom-model-1",
            "api_key": api_key,
        },
    )
    assert_no_url_leak(r_fallback, "Successfully connected to Custom API provider.")

    # 4. OpenAI-compatible provider success omits URL details
    monkeypatch.setattr("requests.Session.request", lambda *args, **kwargs: Resp200())
    r_openai = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "openai_compatible",
            "base_url": f"https://api.secret-tenant.example{sensitive_path}",
            "model": "gpt-4o-mini",
            "api_key": api_key,
        },
    )
    assert_no_url_leak(r_openai, "Successfully connected to OpenAI-compatible provider.")

    # 5. Groq & OpenRouter provider success messages
    r_groq = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "groq",
            "base_url": f"https://api.secret-tenant.example{sensitive_path}",
            "model": "llama-3.3-70b-versatile",
            "api_key": api_key,
        },
    )
    assert_no_url_leak(r_groq, "Successfully connected to Groq provider.")

    r_openrouter = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "openrouter",
            "base_url": f"https://api.secret-tenant.example{sensitive_path}",
            "model": "meta-llama/llama-3.3-70b-instruct",
            "api_key": api_key,
        },
    )
    assert_no_url_leak(r_openrouter, "Successfully connected to OpenRouter provider.")

    # 6. Ollama success omits IP/port/path
    monkeypatch.setenv("ALLOW_LOCAL_CUSTOM_API", "true")
    r_ollama = client.post(
        "/config/test",
        headers={"X-Session-ID": token},
        json={
            "provider": "ollama",
            "base_url": f"http://127.0.0.1:11434{sensitive_path}",
            "model": "qwen2.5:1.5b",
        },
    )
    assert_no_url_leak(r_ollama, "Successfully connected to Ollama.")


# --------------------------------------------------------------------------
# 6. Reject query parameters and fragments; normalize accepted Base URLs
# --------------------------------------------------------------------------


def test_base_url_rejects_query_params_and_fragments_on_test_and_save():
    token = issue_session_token()
    secret_q = "sk-query-leak-99999"
    secret_f = "frag-secret-88888"

    bad_urls = [
        f"https://93.184.216.34/v1?api_key={secret_q}",
        f"https://93.184.216.34/v1#{secret_f}",
        f"https://93.184.216.34/v1?api_key={secret_q}#{secret_f}",
        "https://93.184.216.34/v1?",
        "https://93.184.216.34/v1#",
    ]

    for bad_url in bad_urls:
        for endpoint in ("/config/test", "/config/save"):
            res = client.post(
                endpoint,
                headers={"X-Session-ID": token},
                json={
                    "provider": "custom",
                    "base_url": bad_url,
                    "model": "test-model",
                },
            )
            assert res.status_code == 400
            assert res.json()["detail"] == "Base URL must not contain query parameters or fragments."
            assert secret_q not in res.text
            assert secret_f not in res.text


def test_base_url_normalization_preserves_pinning_and_strips_defaults(monkeypatch):
    from app.llm_client import resolve_and_pin_endpoint

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
    )

    p1 = resolve_and_pin_endpoint("  HTTPS://API.Example.COM:443/openai/v1///  ")
    assert p1.normalized_url == "https://api.example.com/openai/v1"
    assert p1.hostname == "api.example.com"
    assert p1.port == 443
    assert p1.pinned_ips == ("93.184.216.34",)

    p2 = resolve_and_pin_endpoint("HTTPS://API.Example.COM:8443/v1/")
    assert p2.normalized_url == "https://api.example.com:8443/v1"
    assert p2.port == 8443

    p3 = resolve_and_pin_endpoint("https://api.example.com/")
    assert p3.normalized_url == "https://api.example.com"

    # Loopback HTTP strips default port 80 and preserves IPv6 brackets
    p_local_v4 = resolve_and_pin_endpoint("HTTP://127.0.0.1:80/v1/", allow_local=True)
    assert p_local_v4.normalized_url == "http://127.0.0.1/v1"
    assert p_local_v4.port == 80

    p_local_v6 = resolve_and_pin_endpoint("HTTP://[::1]:80/v1/", allow_local=True)
    assert p_local_v6.normalized_url == "http://[::1]/v1"
    assert p_local_v6.hostname == "::1"

    # Save persists normalized URL
    token = issue_session_token()
    save_res = client.post(
        "/config/save",
        headers={"X-Session-ID": token},
        json={
            "provider": "custom",
            "base_url": "HTTPS://API.Example.COM:443/custom/v1/",
            "model": "custom-m",
        },
    )
    assert save_res.status_code == 200
    assert save_res.json()["config"]["base_url"] == "https://api.example.com/custom/v1"


# --------------------------------------------------------------------------
# 7. GET /config/current requires valid session (no unauthenticated disclosure)
# --------------------------------------------------------------------------


def test_config_current_requires_valid_session_and_masks_key():
    import time
    from app.llm_client import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL, register_session_token, set_session_config

    # 1. Missing header -> 401 without revealing default base_url or model
    r_missing = client.get("/config/current")
    assert r_missing.status_code == 401
    assert DEFAULT_OLLAMA_URL not in r_missing.text
    assert DEFAULT_OLLAMA_MODEL not in r_missing.text

    # 2. Invalid/unissued token -> 401 without leaking token
    bad_token = "unissued-current-secret-123456"
    r_invalid = client.get("/config/current", headers={"X-Session-ID": bad_token})
    assert r_invalid.status_code == 401
    assert bad_token not in r_invalid.text
    assert DEFAULT_OLLAMA_URL not in r_invalid.text

    # 3. Expired token -> 401 without leaking token
    exp_token = register_session_token("expired-current-token-123456", ttl_seconds=0)
    time.sleep(0.02)
    r_expired = client.get("/config/current", headers={"X-Session-ID": exp_token})
    assert r_expired.status_code == 401
    assert exp_token not in r_expired.text
    assert DEFAULT_OLLAMA_URL not in r_expired.text

    # 4. Query-parameter session_id still rejected with 400
    valid_token = issue_session_token()
    r_query = client.get(f"/config/current?session_id={valid_token}")
    assert r_query.status_code == 400
    assert valid_token not in r_query.text

    # 5. Valid session retrieves config with masked API key only
    api_key = "sk-current-secret-key-5678"
    set_session_config(
        session_id=valid_token,
        provider="custom",
        base_url="https://93.184.216.34/v1",
        model="custom-model",
        api_key=api_key,
    )
    r_ok = client.get("/config/current", headers={"X-Session-ID": valid_token})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["provider"] == "custom"
    assert body["model"] == "custom-model"
    assert body["has_api_key"] is True
    assert body["masked_key"] == "••••••••5678"
    assert api_key not in r_ok.text

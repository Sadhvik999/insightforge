import io
import logging
import requests
from fastapi.testclient import TestClient

from app.llm_client import chat_completion, issue_session_token, set_session_config
from app.main import GENERIC_INTERNAL_ERROR_MESSAGE, app


client = TestClient(app)


def _csv_bytes():
    return io.BytesIO(b"City,Sales\nDelhi,500\nMumbai,800\n")


def test_inspect_unexpected_exception_returns_generic_500_with_request_id(monkeypatch, caplog):
    secret = "sk-super-secret-inspect-99999"

    def boom(df):
        raise ZeroDivisionError(f"internal crash at /var/app/secret.py with {secret}")

    monkeypatch.setattr("app.main.inspect_dataset", boom)
    token = issue_session_token()

    with caplog.at_level(logging.ERROR, logger="insightforge.api"):
        res = client.post(
            "/inspect",
            headers={"X-Session-ID": token},
            files={"file": ("data.csv", _csv_bytes(), "text/csv")},
        )

    assert res.status_code == 500
    body = res.json()
    assert body["detail"] == GENERIC_INTERNAL_ERROR_MESSAGE
    assert isinstance(body["request_id"], str) and len(body["request_id"]) == 16
    assert res.headers.get("X-Request-ID") == body["request_id"]

    # Nothing sensitive leaked in response
    assert "ZeroDivisionError" not in res.text
    assert "/var/app/secret.py" not in res.text
    assert secret not in res.text

    # Request ID logged server-side with secret scrubbed
    assert body["request_id"] in caplog.text
    assert secret not in caplog.text
    assert "[REDACTED" in caplog.text


def test_clean_unexpected_exception_returns_generic_500_with_request_id(monkeypatch, caplog):
    def boom(*args, **kwargs):
        raise KeyError("secret_internal_column /etc/shadow")

    monkeypatch.setattr("app.main.clean_dataset", boom)
    token = issue_session_token()

    with caplog.at_level(logging.ERROR, logger="insightforge.api"):
        res = client.post(
            "/clean",
            headers={"X-Session-ID": token},
            files={"file": ("data.csv", _csv_bytes(), "text/csv")},
        )

    assert res.status_code == 500
    body = res.json()
    assert body["detail"] == GENERIC_INTERNAL_ERROR_MESSAGE
    assert res.headers.get("X-Request-ID") == body["request_id"]
    assert "/etc/shadow" not in res.text
    assert "secret_internal_column" not in res.text
    assert token not in res.text
    assert token not in caplog.text


def test_analyze_unexpected_exception_returns_generic_500_and_scrubs_api_key(monkeypatch, caplog):
    api_key = "custom-very-secret-key-123456"
    token = issue_session_token()
    set_session_config(
        session_id=token,
        provider="custom",
        base_url="https://93.184.216.34/v1",
        model="custom-model",
        api_key=api_key,
    )

    def boom(*args, **kwargs):
        raise ZeroDivisionError(
            f"Crash reading /srv/app/model.bin Authorization: Bearer {api_key} X-Session-ID: {token}"
        )

    monkeypatch.setattr("app.main.analyze_dataset", boom)

    with caplog.at_level(logging.ERROR, logger="insightforge.api"):
        res = client.post(
            "/analyze",
            headers={"X-Session-ID": token},
            data={"question": "Summarize"},
            files={"file": ("data.csv", _csv_bytes(), "text/csv")},
        )

    assert res.status_code == 500
    body = res.json()
    assert body["detail"] == GENERIC_INTERNAL_ERROR_MESSAGE
    assert res.headers.get("X-Request-ID") == body["request_id"]
    assert api_key not in res.text
    assert token not in res.text
    assert "/srv/app/model.bin" not in res.text

    assert body["request_id"] in caplog.text
    assert api_key not in caplog.text
    assert token not in caplog.text


def test_global_exception_handler_catches_unhandled_exceptions(monkeypatch, caplog):
    def boom():
        raise AssertionError("unhandled path /root/private.key")

    monkeypatch.setattr("app.main.health_check", boom)
    # Re-registering route isn't needed if we monkeypatch the helper used by an endpoint
    def boom_ip(request):
        raise AssertionError("unhandled path /root/private.key")

    monkeypatch.setattr("app.main._get_client_ip", boom_ip)
    safe_client = TestClient(app, raise_server_exceptions=False)

    with caplog.at_level(logging.ERROR, logger="insightforge.api"):
        res = safe_client.post("/config/session")

    assert res.status_code == 500
    body = res.json()
    assert body["detail"] == GENERIC_INTERNAL_ERROR_MESSAGE
    assert res.headers.get("X-Request-ID") == body["request_id"]
    assert "/root/private.key" not in res.text
    assert "AssertionError" not in res.text
    assert body["request_id"] in caplog.text


def test_expected_http_errors_preserve_status_and_safe_detail():
    # 401 missing session on /analyze
    r401 = client.post("/analyze", data={"question": "hi"}, files={"file": ("a.csv", _csv_bytes(), "text/csv")})
    assert r401.status_code == 401
    assert "session token" in r401.json()["detail"].lower()
    assert r401.headers.get("X-Request-ID")

    # 400 non-CSV on /inspect (with valid session)
    token = issue_session_token()
    r400 = client.post(
        "/inspect",
        headers={"X-Session-ID": token},
        files={"file": ("bad.txt", io.BytesIO(b"hi"), "text/plain")},
    )
    assert r400.status_code == 400
    assert "Only CSV files are supported" in r400.json()["detail"]

    # 404 nonexistent download
    r404 = client.get(
        "/clean/download/0123456789abcdef0123456789abcdef",
        headers={"X-Session-ID": token},
    )
    assert r404.status_code == 404
    assert "not found" in r404.json()["detail"].lower()


def test_provider_errors_never_leak_api_keys_or_urls(monkeypatch):
    api_key = "sk-provider-secret-key-888888"

    def fail_conn(*args, **kwargs):
        raise requests.exceptions.ConnectionError(
            f"HTTPSConnectionPool(host='secret.internal', port=443): Authorization: Bearer {api_key} /internal/path"
        )

    monkeypatch.setattr("requests.Session.request", fail_conn)

    token = issue_session_token()
    set_session_config(
        session_id=token,
        provider="custom",
        base_url="https://93.184.216.34/v1",
        model="custom-model",
        api_key=api_key,
    )

    try:
        chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            session_config={
                "provider": "custom",
                "base_url": "https://93.184.216.34/v1",
                "model": "custom-model",
                "api_key": api_key,
            },
        )
        assert False, "Expected RuntimeError"
    except RuntimeError as exc:
        msg = str(exc)
        assert api_key not in msg
        assert "Bearer" not in msg
        assert "/internal/path" not in msg
        assert "Could not communicate with AI provider" in msg

    # Via /analyze endpoint, RuntimeError becomes safe 503 without leaking key
    res = client.post(
        "/analyze",
        headers={"X-Session-ID": token},
        data={"question": "Summarize"},
        files={"file": ("data.csv", _csv_bytes(), "text/csv")},
    )
    assert res.status_code == 503
    assert api_key not in res.text
    assert "Bearer" not in res.text
    assert "/internal/path" not in res.text

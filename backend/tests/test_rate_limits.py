import io
import time
from fastapi.testclient import TestClient

from app.conversation_store import CONVERSATIONS
from app.llm_client import (
    _TEST_RATE_LIMITS,
    check_rate_limit,
    cleanup_expired_rate_limits,
    issue_session_token,
    register_session_token,
    reset_connection_test_rate_limits,
)
from app.main import app


client = TestClient(app)


def _csv_bytes():
    return io.BytesIO(b"City,Sales\nDelhi,500\nMumbai,800\n")


def test_session_issuance_rate_limit_by_ip(monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_SESSION_RATE_LIMIT", "2")
    monkeypatch.setenv("INSIGHTFORGE_RATE_LIMIT_WINDOW_SECONDS", "60")

    r1 = client.post("/config/session")
    r2 = client.post("/config/session")
    r3 = client.post("/config/session")

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1
    assert "session" in r3.json()["detail"].lower()

    # Spoofed X-Forwarded-For must NOT bypass IP-based session issuance rate limit
    spoofed = client.post("/config/session", headers={"X-Forwarded-For": "203.0.113.99"})
    assert spoofed.status_code == 429


def test_inspect_rate_limit_and_session_isolation(monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_INSPECT_RATE_LIMIT", "2")
    monkeypatch.setenv("INSIGHTFORGE_RATE_LIMIT_WINDOW_SECONDS", "60")

    session_a = issue_session_token()
    session_b = issue_session_token()

    # Session A allowed up to limit, rejected on 3rd
    assert client.post("/inspect", headers={"X-Session-ID": session_a}, files={"file": ("a.csv", _csv_bytes(), "text/csv")}).status_code == 200
    assert client.post("/inspect", headers={"X-Session-ID": session_a}, files={"file": ("a.csv", _csv_bytes(), "text/csv")}).status_code == 200
    blocked = client.post("/inspect", headers={"X-Session-ID": session_a}, files={"file": ("a.csv", _csv_bytes(), "text/csv")})
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert session_a not in blocked.text

    # Session B is isolated and still allowed
    ok_b = client.post("/inspect", headers={"X-Session-ID": session_b}, files={"file": ("b.csv", _csv_bytes(), "text/csv")})
    assert ok_b.status_code == 200

    # Missing session token returns 401 and does NOT fall back to IP-based rate limiting
    missing_res = client.post("/inspect", files={"file": ("m.csv", _csv_bytes(), "text/csv")})
    assert missing_res.status_code == 401
    assert "session token" in missing_res.json()["detail"].lower()
    assert not any(key.startswith("inspect:ip:") for key in _TEST_RATE_LIMITS)

    # Invalid explicit session token returns 401 instead of creating a spoofed bucket
    bad_res = client.post("/inspect", headers={"X-Session-ID": "invalid-spoof-token-1234"}, files={"file": ("x.csv", _csv_bytes(), "text/csv")})
    assert bad_res.status_code == 401
    assert "invalid-spoof-token-1234" not in bad_res.text

    # Expired session token returns 401 and does NOT leak the token
    expired_token = register_session_token("expired-inspect-token-1234", ttl_seconds=0)
    time.sleep(0.02)
    expired_res = client.post("/inspect", headers={"X-Session-ID": expired_token}, files={"file": ("e.csv", _csv_bytes(), "text/csv")})
    assert expired_res.status_code == 401
    assert expired_token not in expired_res.text


def test_clean_rate_limit_per_session_and_requires_auth(monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_CLEAN_RATE_LIMIT", "2")
    monkeypatch.setenv("INSIGHTFORGE_RATE_LIMIT_WINDOW_SECONDS", "60")

    session_a = issue_session_token()
    session_b = issue_session_token()
    assert client.post("/clean", headers={"X-Session-ID": session_a}, files={"file": ("a.csv", _csv_bytes(), "text/csv")}).status_code == 200
    assert client.post("/clean", headers={"X-Session-ID": session_a}, files={"file": ("a.csv", _csv_bytes(), "text/csv")}).status_code == 200
    blocked = client.post("/clean", headers={"X-Session-ID": session_a}, files={"file": ("a.csv", _csv_bytes(), "text/csv")})
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1

    # Session B is isolated from session A's limit
    assert client.post("/clean", headers={"X-Session-ID": session_b}, files={"file": ("b.csv", _csv_bytes(), "text/csv")}).status_code == 200

    # Missing or invalid session token returns 401
    assert client.post("/clean", files={"file": ("u1.csv", _csv_bytes(), "text/csv")}).status_code == 401
    bad = client.post("/clean", headers={"X-Session-ID": "bad-clean-token-123456"}, files={"file": ("x.csv", _csv_bytes(), "text/csv")})
    assert bad.status_code == 401


def test_download_rate_limit_auth_and_cross_session_isolation(monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_DOWNLOAD_RATE_LIMIT", "2")
    monkeypatch.setenv("INSIGHTFORGE_RATE_LIMIT_WINDOW_SECONDS", "60")

    session_a = issue_session_token()
    session_b = issue_session_token()

    clean_res = client.post(
        "/clean",
        headers={"X-Session-ID": session_a},
        files={"file": ("dl.csv", _csv_bytes(), "text/csv")},
    )
    assert clean_res.status_code == 200
    dl_url = clean_res.json()["download_url"]

    # Missing, invalid, and expired sessions are rejected with 401 before rate limiting
    assert client.get(dl_url).status_code == 401
    bad_tok = "invalid-download-token-1234"
    bad_res = client.get(dl_url, headers={"X-Session-ID": bad_tok})
    assert bad_res.status_code == 401
    assert bad_tok not in bad_res.text

    exp_tok = register_session_token("expired-download-rl-1234", ttl_seconds=0)
    time.sleep(0.02)
    assert client.get(dl_url, headers={"X-Session-ID": exp_tok}).status_code == 401

    # Owner succeeds up to configured download limit, then receives 429 with Retry-After
    assert client.get(dl_url, headers={"X-Session-ID": session_a}).status_code == 200
    assert client.get(dl_url, headers={"X-Session-ID": session_a}).status_code == 200
    blocked = client.get(dl_url, headers={"X-Session-ID": session_a})
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert session_a not in blocked.text

    # Session B is isolated from A's rate limit, yet gets generic 404 on A's export
    cross = client.get(dl_url, headers={"X-Session-ID": session_b})
    assert cross.status_code == 404
    assert session_a not in cross.text
    assert session_b not in cross.text


def test_analyze_rate_limit_and_ownership_preserved(monkeypatch):
    CONVERSATIONS.clear()
    monkeypatch.setenv("INSIGHTFORGE_ANALYZE_RATE_LIMIT", "2")
    monkeypatch.setenv("INSIGHTFORGE_RATE_LIMIT_WINDOW_SECONDS", "60")

    def fake_analyze(df, question, conversation_history=None, session_config=None):
        return {
            "question": question,
            "selected_tool": "get_dataset_summary",
            "arguments": {},
            "summary": "OK",
            "key_findings": [],
            "results": {"total_rows": len(df)},
            "tool_results": [],
            "tool_calls_count": 1,
            "stop_reason": "completed",
            "conversation_history": [{"role": "user", "content": question}],
        }

    monkeypatch.setattr("app.main.analyze_dataset", fake_analyze)

    # Missing/invalid session tokens still return 401
    assert client.post("/analyze", data={"question": "q"}, files={"file": ("a.csv", _csv_bytes(), "text/csv")}).status_code == 401
    assert client.post("/analyze", headers={"X-Session-ID": "unissued-token-123456"}, data={"question": "q"}, files={"file": ("a.csv", _csv_bytes(), "text/csv")}).status_code == 401

    session_a = issue_session_token()
    session_b = issue_session_token()

    r1 = client.post("/analyze", headers={"X-Session-ID": session_a}, data={"question": "First"}, files={"file": ("a.csv", _csv_bytes(), "text/csv")})
    assert r1.status_code == 200
    conv_id = r1.json()["conversation_id"]

    # Second request (follow-up) succeeds
    r2 = client.post("/analyze", headers={"X-Session-ID": session_a}, data={"question": "Second", "conversation_id": conv_id})
    assert r2.status_code == 200

    # Third request hits 429 with Retry-After and no token leak
    r3 = client.post("/analyze", headers={"X-Session-ID": session_a}, data={"question": "Third", "conversation_id": conv_id})
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1
    assert session_a not in r3.text

    # Session B is not rate-limited by A, yet still gets 403 trying to read A's conversation
    cross = client.post("/analyze", headers={"X-Session-ID": session_b}, data={"question": "Steal", "conversation_id": conv_id})
    assert cross.status_code == 403

    CONVERSATIONS.clear()


def test_config_test_rate_limit_includes_retry_after_and_env_override(monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_CONFIG_TEST_SESSION_RATE_LIMIT", "1")
    monkeypatch.setenv("INSIGHTFORGE_CONFIG_TEST_IP_RATE_LIMIT", "10")
    monkeypatch.setenv("INSIGHTFORGE_RATE_LIMIT_WINDOW_SECONDS", "60")

    monkeypatch.setattr(
        "app.main.verify_provider_connection",
        lambda **kwargs: {"success": True, "message": "Connected"},
    )

    token = issue_session_token()
    r1 = client.post("/config/test", headers={"X-Session-ID": token}, json={"provider": "ollama"})
    r2 = client.post("/config/test", headers={"X-Session-ID": token}, json={"provider": "ollama"})

    assert r1.status_code == 200
    assert r2.status_code == 429
    assert int(r2.headers["Retry-After"]) >= 1
    assert token not in r2.text


def test_rate_limit_window_resets_and_key_cap_enforced(monkeypatch):
    reset_connection_test_rate_limits()
    monkeypatch.setenv("INSIGHTFORGE_MAX_RATE_LIMIT_KEYS", "2")

    allowed1, retry1 = check_rate_limit("k1", max_requests=1, window_seconds=1)
    assert allowed1 is True and retry1 == 0
    allowed2, retry2 = check_rate_limit("k1", max_requests=1, window_seconds=1)
    assert allowed2 is False and retry2 >= 1

    # Second distinct key allowed; third blocked by key cap
    assert check_rate_limit("k2", max_requests=1, window_seconds=1)[0] is True
    cap_allowed, cap_retry = check_rate_limit("k3", max_requests=1, window_seconds=1)
    assert cap_allowed is False and cap_retry == 1

    # Wait for 1s window to expire; stale buckets are purged and new keys succeed again
    time.sleep(1.05)
    assert cleanup_expired_rate_limits(window_seconds=1) == 2
    assert _TEST_RATE_LIMITS == {}
    assert check_rate_limit("k3", max_requests=1, window_seconds=1)[0] is True

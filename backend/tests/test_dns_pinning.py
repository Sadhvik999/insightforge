import http.server
import socket
import threading
import pytest
import requests

import app.llm_client as llm_client
from app.llm_client import (
    PinnedEndpoint,
    _PinnedDNSHTTPAdapter,
    _create_pinned_session,
    _pinned_request,
    chat_completion,
    is_ip_private_or_restricted,
    resolve_and_pin_endpoint,
    verify_provider_connection,
)


def _addrinfo(ip: str, port: int = 443):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    addr = (ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port)
    return (family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", addr)


class _OneShotHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def _start_server(handler_cls):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


# --------------------------------------------------------------------------
# 1. DNS resolution & IP classification tests
# --------------------------------------------------------------------------


def test_public_hostname_resolves_to_pinned_public_ip(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [_addrinfo("93.184.216.34", port)],
    )
    pinned = resolve_and_pin_endpoint("https://api.example.com/v1/")
    assert pinned.normalized_url == "https://api.example.com/v1"
    assert pinned.scheme == "https"
    assert pinned.hostname == "api.example.com"
    assert pinned.port == 443
    assert pinned.pinned_ips == ("93.184.216.34",)
    assert pinned.is_local_allowed is False


def test_public_hostname_resolves_ipv4_and_ipv6_public_ips(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [
            _addrinfo("93.184.216.34", port),
            _addrinfo("2606:2800:220:1:248:1893:25c8:1946", port),
            _addrinfo("93.184.216.34", port),  # duplicate ignored
        ],
    )
    pinned = resolve_and_pin_endpoint("https://dualstack.example.com:8443/v1")
    assert pinned.port == 8443
    assert pinned.pinned_ips == (
        "93.184.216.34",
        "2606:2800:220:1:248:1893:25c8:1946",
    )


@pytest.mark.parametrize(
    "blocked_ip",
    [
        "127.0.0.1",
        "10.0.0.5",
        "172.16.0.10",
        "192.168.1.25",
        "169.254.169.254",
        "100.64.0.1",  # CGNAT
        "0.0.0.0",
        "224.0.0.1",  # multicast
        "240.0.0.1",  # reserved
        "192.0.2.1",  # documentation / non-global
        "::1",
        "fc00::1",
        "fe80::1",
        "fd00:ec2::254",  # AWS IPv6 metadata
        "ff02::1",  # IPv6 multicast
        "::",
        "::ffff:127.0.0.1",  # IPv4-mapped loopback
        "::ffff:169.254.169.254",  # IPv4-mapped metadata
        "::ffff:10.0.0.1",  # IPv4-mapped private
    ],
)
def test_hostname_resolving_to_restricted_ip_is_rejected(monkeypatch, blocked_ip):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [_addrinfo(blocked_ip, port)],
    )
    with pytest.raises(ValueError, match="restricted IP address"):
        resolve_and_pin_endpoint("https://evil.example.com/v1")


def test_mixed_public_and_private_dns_results_are_rejected(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [
            _addrinfo("93.184.216.34", port),
            _addrinfo("10.0.0.1", port),
        ],
    )
    with pytest.raises(ValueError, match="restricted IP address"):
        resolve_and_pin_endpoint("https://mixed.example.com/v1")

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [
            _addrinfo("93.184.216.34", port),
            _addrinfo("169.254.169.254", port),
        ],
    )
    with pytest.raises(ValueError, match="restricted IP address"):
        resolve_and_pin_endpoint("https://mixed-meta.example.com/v1")


def test_ipv6_zone_identifier_rejected():
    with pytest.raises(ValueError, match="zone identifier"):
        resolve_and_pin_endpoint("https://[fe80::1%eth0]/v1")


def test_ip_classification_accepts_public_and_rejects_mapped_private():
    import ipaddress

    assert is_ip_private_or_restricted(ipaddress.ip_address("93.184.216.34")) is False
    assert is_ip_private_or_restricted(ipaddress.ip_address("100.64.0.1")) is True
    assert is_ip_private_or_restricted(ipaddress.ip_address("224.0.0.1")) is True
    assert is_ip_private_or_restricted(ipaddress.ip_address("::ffff:127.0.0.1")) is True


# --------------------------------------------------------------------------
# 2. DNS rebinding TOCTOU elimination & actual pinned TCP connection tests
# --------------------------------------------------------------------------


def test_dns_rebinding_between_validation_and_connect_is_blocked(monkeypatch):
    getaddrinfo_calls = []
    connect_targets = []

    def rebinder_getaddrinfo(host, port, **kwargs):
        getaddrinfo_calls.append((host, port))
        if len(getaddrinfo_calls) == 1:
            return [_addrinfo("93.184.216.34", port)]
        # Subsequent DNS lookup would rebind to loopback / metadata!
        return [_addrinfo("169.254.169.254", port)]

    def fake_connect(self, address):
        connect_targets.append(address)
        raise OSError("Simulated connect stop after verifying pinned address")

    monkeypatch.setattr(socket, "getaddrinfo", rebinder_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", fake_connect)

    res = verify_provider_connection(
        provider="custom",
        base_url="https://rebinding.attacker.example/v1",
        model="test-model",
        api_key="sk-test-secret-1234",
    )

    assert res["success"] is False
    # DNS was resolved exactly once (during validation) — NEVER again at connect time!
    assert len(getaddrinfo_calls) == 1
    # Socket attempted to connect strictly to the validated public IP, NOT 169.254.169.254!
    assert connect_targets == [("93.184.216.34", 443)]
    assert "sk-test-secret-1234" not in res["detail"]


def test_verify_fallback_models_to_chat_reuses_single_dns_resolution(monkeypatch):
    getaddrinfo_calls = []

    def fake_getaddrinfo(host, port, **kwargs):
        getaddrinfo_calls.append((host, port))
        return [_addrinfo("93.184.216.34", port)]

    class Resp404:
        status_code = 404
        is_redirect = False

    class Resp200:
        status_code = 200
        is_redirect = False

    methods = []

    def fake_request(self, method, url, **kwargs):
        methods.append(method)
        assert kwargs.get("allow_redirects") is False
        assert kwargs.get("verify") is True
        return Resp404() if method == "GET" else Resp200()

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr("requests.Session.request", fake_request)

    res = verify_provider_connection(
        provider="custom",
        base_url="https://proxy.example.com/v1",
        model="custom-m",
        api_key="sk-proxy-key",
    )
    assert res["success"] is True
    assert methods == ["GET", "POST"]
    assert len(getaddrinfo_calls) == 1


def test_real_pinned_http_connection_uses_pinned_ip_and_preserves_host_header(monkeypatch):
    received = {}

    class CaptureHandler(_OneShotHandler):
        def do_GET(self):
            received["path"] = self.path
            received["host"] = self.headers.get("Host")
            received["auth"] = self.headers.get("Authorization")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data": []}')

    server, port = _start_server(CaptureHandler)
    try:
        # Poison DNS to prove zero getaddrinfo calls occur during connection
        def fail_dns(*args, **kwargs):
            raise AssertionError("socket.getaddrinfo must not be called during pinned connect")

        monkeypatch.setattr(socket, "getaddrinfo", fail_dns)

        pinned = PinnedEndpoint(
            normalized_url=f"http://pinned-host.example:{port}/v1",
            scheme="http",
            hostname="pinned-host.example",
            port=port,
            pinned_ips=("127.0.0.1",),
            is_local_allowed=True,
        )
        res = _pinned_request(
            "GET",
            pinned,
            "/models",
            headers={"Authorization": "Bearer secret-pin-token"},
            timeout=(3, 5),
        )
        assert res.status_code == 200
        assert received["path"] == "/v1/models"
        assert received["host"] == f"pinned-host.example:{port}"
        assert received["auth"] == "Bearer secret-pin-token"
    finally:
        server.shutdown()
        server.server_close()


# --------------------------------------------------------------------------
# 3. TLS SNI & certificate hostname verification tests
# --------------------------------------------------------------------------


def test_https_connection_preserves_hostname_for_sni_and_cert_verification(monkeypatch):
    import ssl
    captured = {}

    def fake_getaddrinfo(host, port, **kwargs):
        return [_addrinfo("93.184.216.34", port)]

    def fake_connect(self, address):
        captured["tcp_address"] = address

    def fake_ssl_wrap_socket(sock, server_hostname=None, cert_reqs=None, assert_hostname=None, ssl_context=None, **kwargs):
        captured["server_hostname"] = server_hostname
        captured["cert_reqs"] = cert_reqs
        captured["ssl_context"] = ssl_context
        captured["assert_hostname"] = assert_hostname
        raise OSError("Stop after TLS parameter capture")

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", fake_connect)
    monkeypatch.setattr(
        "urllib3.connection.ssl_wrap_socket",
        fake_ssl_wrap_socket,
    )

    pinned = resolve_and_pin_endpoint("https://api.tls-check.example/v1")
    with pytest.raises(requests.exceptions.RequestException):
        _pinned_request("GET", pinned, "/models", timeout=(3, 5))

    # TCP connected strictly to the validated IP, while TLS SNI and cert verification
    # retained the original hostname and CERT_REQUIRED!
    assert captured["tcp_address"] == ("93.184.216.34", 443)
    assert captured["server_hostname"] == "api.tls-check.example"
    if captured["cert_reqs"] is not None:
        assert str(captured["cert_reqs"]) in ("2", "VerifyMode.CERT_REQUIRED", "CERT_REQUIRED")
    else:
        assert captured["ssl_context"] is not None
        assert captured["ssl_context"].verify_mode == ssl.CERT_REQUIRED
        assert captured["ssl_context"].check_hostname is True


def test_pinned_adapter_rejects_verify_false_proxies_and_mismatched_target():
    pinned = PinnedEndpoint(
        normalized_url="https://api.example.com/v1",
        scheme="https",
        hostname="api.example.com",
        port=443,
        pinned_ips=("93.184.216.34",),
        is_local_allowed=False,
    )
    adapter = _PinnedDNSHTTPAdapter(pinned)

    req_ok = requests.Request("GET", "https://api.example.com/v1/models").prepare()
    with pytest.raises(ValueError, match="TLS certificate verification cannot be disabled"):
        adapter.send(req_ok, verify=False)

    with pytest.raises(ValueError, match="Proxies are not permitted"):
        adapter.send(req_ok, proxies={"https": "http://127.0.0.1:8888"})

    req_wrong_host = requests.Request("GET", "https://other.example.com/v1/models").prepare()
    with pytest.raises(ValueError, match="does not match the validated pinned endpoint"):
        adapter.send(req_wrong_host)

    req_wrong_port = requests.Request("GET", "https://api.example.com:8443/v1/models").prepare()
    with pytest.raises(ValueError, match="does not match the validated pinned endpoint"):
        adapter.send(req_wrong_port)

    req_wrong_scheme = requests.Request("GET", "http://api.example.com/v1/models").prepare()
    with pytest.raises(ValueError, match="does not match the validated pinned endpoint"):
        adapter.send(req_wrong_scheme)


def test_pinned_session_ignores_environment_proxies(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    pinned = PinnedEndpoint(
        normalized_url="https://api.example.com/v1",
        scheme="https",
        hostname="api.example.com",
        port=443,
        pinned_ips=("93.184.216.34",),
        is_local_allowed=False,
    )
    with _create_pinned_session(pinned) as session:
        assert session.trust_env is False
        assert session.verify is True
        with pytest.raises(requests.exceptions.TooManyRedirects):
            list(session.resolve_redirects(requests.Response(), requests.Request("GET", "https://api.example.com").prepare(), yield_requests=False))


# --------------------------------------------------------------------------
# 4. Real redirect rejection test
# --------------------------------------------------------------------------


def test_real_redirect_is_not_followed_and_never_receives_api_key():
    target_hits = []

    class TargetHandler(_OneShotHandler):
        def do_GET(self):
            target_hits.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()

    target_server, target_port = _start_server(TargetHandler)

    class RedirectHandler(_OneShotHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/steal")
            self.end_headers()

    redirect_server, redirect_port = _start_server(RedirectHandler)

    try:
        pinned = PinnedEndpoint(
            normalized_url=f"http://127.0.0.1:{redirect_port}",
            scheme="http",
            hostname="127.0.0.1",
            port=redirect_port,
            pinned_ips=("127.0.0.1",),
            is_local_allowed=True,
        )
        res = _pinned_request(
            "GET",
            pinned,
            "/models",
            headers={"Authorization": "Bearer super-secret-key"},
            timeout=(3, 5),
        )
        assert res.status_code == 302
        assert target_hits == []
    finally:
        redirect_server.shutdown()
        redirect_server.server_close()
        target_server.shutdown()
        target_server.server_close()


def test_verify_provider_connection_blocks_real_local_redirect(monkeypatch):
    monkeypatch.setenv("ALLOW_LOCAL_CUSTOM_API", "true")
    target_hits = []

    class TargetHandler(_OneShotHandler):
        def do_GET(self):
            target_hits.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()

    target_server, target_port = _start_server(TargetHandler)

    class RedirectHandler(_OneShotHandler):
        def do_GET(self):
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/steal")
            self.end_headers()

    redirect_server, redirect_port = _start_server(RedirectHandler)

    try:
        res = verify_provider_connection(
            provider="custom",
            base_url=f"http://127.0.0.1:{redirect_port}",
            model="local-m",
            api_key="sk-never-redirect-me",
        )
        assert res["success"] is False
        assert "Redirects are not permitted" in res["detail"]
        assert "sk-never-redirect-me" not in res["detail"]
        assert target_hits == []
    finally:
        redirect_server.shutdown()
        redirect_server.server_close()
        target_server.shutdown()
        target_server.server_close()


# --------------------------------------------------------------------------
# 5. Local Ollama exception vs remote private network isolation
# --------------------------------------------------------------------------


def test_local_ollama_exception_and_remote_private_block(monkeypatch):
    # Disabled by default / when ALLOW_LOCAL_CUSTOM_API=false
    monkeypatch.setenv("ALLOW_LOCAL_CUSTOM_API", "false")
    with pytest.raises(ValueError, match="disabled by policy"):
        resolve_and_pin_endpoint("http://localhost:11434")

    # Enabled for local development
    monkeypatch.setenv("ALLOW_LOCAL_CUSTOM_API", "true")
    pinned_local = resolve_and_pin_endpoint("http://127.0.0.1:11434")
    assert pinned_local.is_local_allowed is True
    assert pinned_local.pinned_ips == ("127.0.0.1",)

    pinned_v6 = resolve_and_pin_endpoint("http://[::1]:11434")
    assert pinned_v6.is_local_allowed is True
    assert pinned_v6.pinned_ips == ("::1",)

    # *.localhost resolving to non-loopback is rejected even with ALLOW_LOCAL_CUSTOM_API=true
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [_addrinfo("169.254.169.254", port)],
    )
    with pytest.raises(ValueError, match="non-loopback IP address"):
        resolve_and_pin_endpoint("http://spoofed.localhost:11434")

    # Remote private network IPs remain strictly blocked even when ALLOW_LOCAL_CUSTOM_API=true
    for bad in ("https://10.0.0.1/v1", "https://192.168.1.50/v1", "https://172.16.0.1/v1"):
        with pytest.raises(ValueError, match="restricted range"):
            resolve_and_pin_endpoint(bad)


def test_local_ollama_real_http_chat_and_connection_test(monkeypatch):
    monkeypatch.setenv("ALLOW_LOCAL_CUSTOM_API", "true")

    class OllamaHandler(_OneShotHandler):
        def do_GET(self):
            if self.path == "/api/tags":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"models": []}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path == "/api/chat":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    b'{"message": {"role": "assistant", "content": "Hello from local Ollama"}}'
                )
                return
            self.send_response(404)
            self.end_headers()

    server, port = _start_server(OllamaHandler)
    try:
        conn_res = verify_provider_connection(
            provider="ollama",
            base_url=f"http://127.0.0.1:{port}",
            model="qwen2.5:1.5b",
        )
        assert conn_res["success"] is True

        msg = chat_completion(
            messages=[{"role": "user", "content": "ping"}],
            session_config={
                "provider": "ollama",
                "base_url": f"http://127.0.0.1:{port}",
                "model": "qwen2.5:1.5b",
            },
        )
        assert msg["content"] == "Hello from local Ollama"
    finally:
        server.shutdown()
        server.server_close()


def test_openai_compatible_chat_completion_preserves_behavior_with_pinning(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [_addrinfo("93.184.216.34", port)],
    )
    captured = {}

    def fake_request(self, method, url, **kwargs):
        captured["method"] = method
        captured["url"] = url
        captured["headers"] = kwargs.get("headers")
        captured["timeout"] = kwargs.get("timeout")
        captured["allow_redirects"] = kwargs.get("allow_redirects")
        captured["verify"] = kwargs.get("verify")

        class MockResp:
            status_code = 200
            is_redirect = False

            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_summary",
                                            "arguments": '{"limit": 5}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }

        return MockResp()

    monkeypatch.setattr("requests.Session.request", fake_request)

    result = llm_client.chat_completion(
        messages=[{"role": "user", "content": "summarize"}],
        session_config={
            "provider": "custom",
            "base_url": "https://api.openai-compat.example/v1",
            "model": "test-model",
            "api_key": "sk-compat-key-1234",
        },
        timeout=45,
    )
    assert captured["method"] == "POST"
    assert captured["url"] == "https://api.openai-compat.example/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-compat-key-1234"
    assert captured["timeout"] == (5, 45)
    assert captured["allow_redirects"] is False
    assert captured["verify"] is True
    assert result["tool_calls"][0]["function"]["arguments"] == {"limit": 5}


# --------------------------------------------------------------------------
# 6. Named cloud providers reject loopback even when ALLOW_LOCAL_CUSTOM_API=true
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "provider",
    ["openai", "openai_compatible", "groq", "openrouter", "OpenAI"],
)
@pytest.mark.parametrize(
    "loopback_url",
    [
        "http://127.0.0.1:8080/v1",
        "https://127.0.0.1:8080/v1",
        "http://localhost:8080/v1",
        "http://[::1]:8080/v1",
    ],
)
def test_named_cloud_providers_reject_loopback_even_when_local_enabled(
    monkeypatch, provider, loopback_url
):
    from app.llm_client import issue_session_token, set_session_config

    monkeypatch.setenv("ALLOW_LOCAL_CUSTOM_API", "true")
    token = issue_session_token()
    api_key = "sk-cloud-loopback-test-1234"

    # 1. set_session_config rejects loopback
    with pytest.raises(ValueError, match="disabled by policy"):
        set_session_config(
            session_id=token,
            provider=provider,
            api_key=api_key,
            model="test-model",
            base_url=loopback_url,
        )

    # 2. verify_provider_connection rejects loopback
    verify_res = verify_provider_connection(
        provider=provider,
        api_key=api_key,
        model="test-model",
        base_url=loopback_url,
    )
    assert verify_res["success"] is False
    assert "disabled by policy" in verify_res["detail"]

    # 3. chat_completion rejects loopback
    with pytest.raises(ValueError, match="disabled by policy"):
        chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            session_config={
                "provider": provider,
                "api_key": api_key,
                "model": "test-model",
                "base_url": loopback_url,
            },
        )


def test_ollama_and_custom_api_local_loopback_policy(monkeypatch):
    from app.llm_client import issue_session_token, set_session_config

    token = issue_session_token()

    # Disabled when ALLOW_LOCAL_CUSTOM_API=false
    monkeypatch.setenv("ALLOW_LOCAL_CUSTOM_API", "false")
    with pytest.raises(ValueError, match="disabled by policy"):
        set_session_config(token, provider="ollama", model="qwen2.5:1.5b", base_url="http://127.0.0.1:11434")
    with pytest.raises(ValueError, match="disabled by policy"):
        set_session_config(token, provider="custom", model="local-m", base_url="http://127.0.0.1:8000/v1")

    # Allowed when ALLOW_LOCAL_CUSTOM_API=true
    monkeypatch.setenv("ALLOW_LOCAL_CUSTOM_API", "true")
    saved_ollama = set_session_config(
        token, provider="ollama", model="qwen2.5:1.5b", base_url="http://127.0.0.1:11434"
    )
    assert saved_ollama["provider"] == "ollama"
    assert saved_ollama["base_url"] == "http://127.0.0.1:11434"

    saved_custom = set_session_config(
        token, provider="custom", model="local-m", base_url="http://127.0.0.1:8000/v1"
    )
    assert saved_custom["provider"] == "custom"
    assert saved_custom["base_url"] == "http://127.0.0.1:8000/v1"

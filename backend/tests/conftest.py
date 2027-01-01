import os
import pytest

from app.llm_client import reset_connection_test_rate_limits


@pytest.fixture(autouse=True)
def default_allow_local_dev(monkeypatch):
    """
    During test suite execution, permit local dev endpoints (loopback) by default,
    unless explicitly overridden by a specific test via monkeypatch.setenv.
    In production environments without this flag, ALLOW_LOCAL_CUSTOM_API defaults to false.
    """
    if "ALLOW_LOCAL_CUSTOM_API" not in os.environ:
        monkeypatch.setenv("ALLOW_LOCAL_CUSTOM_API", "true")


@pytest.fixture(autouse=True)
def reset_rate_limits():
    """Isolate in-memory rate-limit counters between test functions."""
    reset_connection_test_rate_limits()
    yield
    reset_connection_test_rate_limits()

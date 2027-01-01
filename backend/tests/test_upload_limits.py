import io
import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from app.data_loader import (
    DEFAULT_MAX_CSV_COLUMNS,
    DEFAULT_MAX_CSV_ROWS,
    DEFAULT_MAX_UPLOAD_BYTES,
    UploadTooLargeError,
    UploadValidationError,
    get_max_csv_columns,
    get_max_csv_rows,
    get_max_upload_bytes,
    load_and_validate_uploaded_csv,
)
from app.llm_client import issue_session_token
from app.main import app


client = TestClient(app)


def test_env_limit_helpers_validate_positive_integers(monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_MAX_UPLOAD_BYTES", "2048")
    monkeypatch.setenv("INSIGHTFORGE_MAX_CSV_ROWS", "50")
    monkeypatch.setenv("INSIGHTFORGE_MAX_CSV_COLUMNS", "12")
    assert get_max_upload_bytes() == 2048
    assert get_max_csv_rows() == 50
    assert get_max_csv_columns() == 12

    for bad in ["", "0", "-5", "abc", "12.5"]:
        monkeypatch.setenv("INSIGHTFORGE_MAX_UPLOAD_BYTES", bad)
        monkeypatch.setenv("INSIGHTFORGE_MAX_CSV_ROWS", bad)
        monkeypatch.setenv("INSIGHTFORGE_MAX_CSV_COLUMNS", bad)
        assert get_max_upload_bytes() == DEFAULT_MAX_UPLOAD_BYTES
        assert get_max_csv_rows() == DEFAULT_MAX_CSV_ROWS
        assert get_max_csv_columns() == DEFAULT_MAX_CSV_COLUMNS


def test_file_at_and_above_byte_limit(monkeypatch):
    exact_csv = b"a,b\n1,2\n"
    monkeypatch.setenv("INSIGHTFORGE_MAX_UPLOAD_BYTES", str(len(exact_csv)))
    headers = {"X-Session-ID": issue_session_token()}

    # Exactly at byte limit succeeds on /inspect and /clean
    ok_res = client.post(
        "/inspect",
        headers=headers,
        files={"file": ("exact.csv", io.BytesIO(exact_csv), "text/csv")},
    )
    assert ok_res.status_code == 200
    assert ok_res.json()["rows"] == 1

    # 1 byte over limit returns HTTP 413 even without Content-Length hint
    over_csv = exact_csv + b" "
    too_large_res = client.post(
        "/inspect",
        headers=headers,
        files={"file": ("over.csv", io.BytesIO(over_csv), "text/csv")},
    )
    assert too_large_res.status_code == 413
    assert "exceeds the maximum allowed size" in too_large_res.json()["detail"]

    clean_res = client.post(
        "/clean",
        headers={"X-Session-ID": issue_session_token()},
        files={"file": ("over.csv", io.BytesIO(over_csv), "text/csv")},
    )
    assert clean_res.status_code == 413

    # Direct helper check ensures UploadTooLargeError is raised independent of headers
    upload = UploadFile(filename="over.csv", file=io.BytesIO(over_csv))
    with pytest.raises(UploadTooLargeError):
        load_and_validate_uploaded_csv(upload)


def test_missing_or_blank_filename_rejected_safely():
    for bad_name in [None, "", "   "]:
        upload = UploadFile(filename=bad_name, file=io.BytesIO(b"a,b\n1,2\n"))
        with pytest.raises(UploadValidationError, match="valid CSV filename"):
            load_and_validate_uploaded_csv(upload)


def test_empty_file_and_missing_header_rejected():
    headers = {"X-Session-ID": issue_session_token()}
    empty_res = client.post(
        "/inspect",
        headers=headers,
        files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")},
    )
    assert empty_res.status_code == 400
    assert "empty" in empty_res.json()["detail"].lower()

    blank_header_res = client.post(
        "/inspect",
        headers=headers,
        files={"file": ("blank.csv", io.BytesIO(b" , \n1,2\n"), "text/csv")},
    )
    assert blank_header_res.status_code == 400
    assert "header" in blank_header_res.json()["detail"].lower()


def test_malformed_csv_and_binary_file_rejected():
    headers = {"X-Session-ID": issue_session_token()}
    malformed = b'a,b\n"unclosed quote,2\n'
    mal_res = client.post(
        "/inspect",
        headers=headers,
        files={"file": ("bad.csv", io.BytesIO(malformed), "text/csv")},
    )
    assert mal_res.status_code == 400
    detail = mal_res.json()["detail"]
    assert "malformed" in detail.lower()
    assert "Traceback" not in detail
    assert "/Users/" not in detail

    # Binary content disguised with .csv extension and text/csv MIME type
    binary_payload = b"PK\x03\x04\x14\x00\x00\x00fake-xlsx-content"
    bin_res = client.post(
        "/clean",
        headers={"X-Session-ID": issue_session_token()},
        files={"file": ("fake.csv", io.BytesIO(binary_payload), "text/csv")},
    )
    assert bin_res.status_code == 400
    assert "invalid csv" in bin_res.json()["detail"].lower()


def test_too_many_columns_and_too_many_rows_rejected(monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_MAX_CSV_COLUMNS", "3")
    monkeypatch.setenv("INSIGHTFORGE_MAX_CSV_ROWS", "2")
    headers = {"X-Session-ID": issue_session_token()}

    # Header exceeds column limit
    wide_header = b"a,b,c,d\n1,2,3,4\n"
    res_wide = client.post(
        "/inspect",
        headers=headers,
        files={"file": ("wide.csv", io.BytesIO(wide_header), "text/csv")},
    )
    assert res_wide.status_code == 400
    assert "column limit" in res_wide.json()["detail"].lower()

    # Data row exceeds column limit even when header is within limit
    wide_row = b"a,b\n1,2,3,4\n"
    res_wide_row = client.post(
        "/inspect",
        headers=headers,
        files={"file": ("wide_row.csv", io.BytesIO(wide_row), "text/csv")},
    )
    assert res_wide_row.status_code == 400
    assert "column limit" in res_wide_row.json()["detail"].lower()

    # Rows exceed row limit
    tall_csv = b"a,b,c\n1,2,3\n4,5,6\n7,8,9\n"
    res_tall = client.post(
        "/clean",
        headers={"X-Session-ID": issue_session_token()},
        files={"file": ("tall.csv", io.BytesIO(tall_csv), "text/csv")},
    )
    assert res_tall.status_code == 400
    assert "row limit" in res_tall.json()["detail"].lower()

    # Exactly at both row and column limits succeeds
    at_limit_csv = b"a,b,c\n1,2,3\n4,5,6\n"
    res_ok = client.post(
        "/inspect",
        headers=headers,
        files={"file": ("ok.csv", io.BytesIO(at_limit_csv), "text/csv")},
    )
    assert res_ok.status_code == 200
    assert res_ok.json()["rows"] == 2
    assert res_ok.json()["columns"] == 3


def test_latin1_csv_remains_supported():
    # Contains non-UTF-8 Latin-1 byte (0xa0 NBSP) like Sample - Superstore.csv
    latin1_csv = b"Name,Value\nCaf\xe9\xa0Shop,42\n"
    res = client.post(
        "/inspect",
        headers={"X-Session-ID": issue_session_token()},
        files={"file": ("latin1.csv", io.BytesIO(latin1_csv), "text/csv")},
    )
    assert res.status_code == 200
    assert res.json()["rows"] == 1
    assert res.json()["columns"] == 2


def test_analyze_skips_agent_execution_when_upload_validation_fails(monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_MAX_UPLOAD_BYTES", "16")
    monkeypatch.setenv("INSIGHTFORGE_MAX_CSV_ROWS", "2")
    monkeypatch.setenv("INSIGHTFORGE_MAX_CSV_COLUMNS", "2")

    called = {"count": 0}

    def fake_analyze(*args, **kwargs):
        called["count"] += 1
        return {
            "question": "q",
            "selected_tool": "get_dataset_summary",
            "arguments": {},
            "summary": "ok",
            "key_findings": [],
            "results": {},
            "tool_results": [],
            "tool_calls_count": 1,
            "stop_reason": "completed",
            "conversation_history": [],
        }

    monkeypatch.setattr("app.main.analyze_dataset", fake_analyze)
    token = issue_session_token()

    # Over byte limit -> 413, agent not called
    over_res = client.post(
        "/analyze",
        headers={"X-Session-ID": token},
        data={"question": "Summarize this"},
        files={"file": ("big.csv", io.BytesIO(b"a,b\n1,2\n3,4\n5,6\n7,8\n"), "text/csv")},
    )
    assert over_res.status_code == 413
    assert called["count"] == 0

    # Malformed CSV -> 400, agent not called
    bad_res = client.post(
        "/analyze",
        headers={"X-Session-ID": token},
        data={"question": "Summarize this"},
        files={"file": ("bad.csv", io.BytesIO(b'a,b\n"x,1\n'), "text/csv")},
    )
    assert bad_res.status_code == 400
    assert called["count"] == 0

    # Valid CSV -> 200, agent executes once
    ok_res = client.post(
        "/analyze",
        headers={"X-Session-ID": token},
        data={"question": "Summarize this"},
        files={"file": ("ok.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")},
    )
    assert ok_res.status_code == 200
    assert called["count"] == 1

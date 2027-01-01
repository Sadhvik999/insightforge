import io
import os
import stat
import threading
import time
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.llm_client import issue_session_token, register_session_token
from app.export_store import (
    EXPORT_DIR,
    ExportCapacityError,
    ExportOwnershipError,
    cleanup_expired_exports,
    clear_all_exports,
    get_cleaned_export,
    save_cleaned_export,
    _EXPORTS,
)

client = TestClient(app)


def _session_headers(token: str | None = None) -> dict[str, str]:
    return {"X-Session-ID": token or issue_session_token()}


def setup_function():
    clear_all_exports()


def teardown_function():
    clear_all_exports()


# --------------------------------------------------------------------------
# 1. Successful cleaning generates a downloadable CSV with security headers
# --------------------------------------------------------------------------
def test_01_successful_cleaning_generates_downloadable_csv():
    headers = _session_headers()
    csv_data = "ID,Score,Status\n1,10.5,active\n2,20.0,pending\n"
    files = {"file": ("students.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")}

    response = client.post("/clean", headers=headers, files=files)
    assert response.status_code == 200
    data = response.json()

    assert "download_id" in data
    assert "download_url" in data
    assert "download_filename" in data
    assert data["download_filename"] == "students_cleaned.csv"
    assert data["download_url"] == f"/clean/download/{data['download_id']}"

    # Request the download endpoint with the owning session
    dl_response = client.get(data["download_url"], headers=headers)
    assert dl_response.status_code == 200
    assert "text/csv" in dl_response.headers.get("content-type", "")
    assert "attachment" in dl_response.headers.get("content-disposition", "").lower()
    assert 'filename="students_cleaned.csv"' in dl_response.headers.get("content-disposition", "")
    assert dl_response.headers.get("cache-control") == "no-store"
    assert dl_response.headers.get("x-content-type-options") == "nosniff"
    assert len(dl_response.text) > 0


# --------------------------------------------------------------------------
# 2. Downloaded CSV contains the cleaned data
# --------------------------------------------------------------------------
def test_02_downloaded_csv_contains_cleaned_data():
    headers = _session_headers()
    csv_data = "Name,Age,Salary\nAlice,30,70000\nBob,25,50000\nCharlie,35,90000\n"
    files = {"file": ("employees.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")}

    response = client.post("/clean", headers=headers, files=files)
    assert response.status_code == 200
    dl_url = response.json()["download_url"]

    dl_response = client.get(dl_url, headers=headers)
    assert dl_response.status_code == 200

    df_cleaned = pd.read_csv(io.BytesIO(dl_response.content))
    assert len(df_cleaned) == 3
    assert list(df_cleaned.columns) == ["Name", "Age", "Salary"]
    assert df_cleaned.iloc[0]["Name"] == "Alice"
    assert df_cleaned.iloc[1]["Salary"] == 50000


# --------------------------------------------------------------------------
# 3. Downloaded CSV does not contain columns dropped by the >=75% rule
# --------------------------------------------------------------------------
def test_03_downloaded_csv_does_not_contain_dropped_columns():
    headers = _session_headers()
    csv_data = "ID,Valid,Sparse\n1,100,A\n2,200,NaN\n3,300,NaN\n4,400,NaN\n"
    files = {"file": ("data.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")}

    response = client.post("/clean", headers=headers, files=files, data={"threshold": "75.0"})
    assert response.status_code == 200
    data = response.json()
    assert "Sparse" not in data["columns"]

    dl_response = client.get(data["download_url"], headers=headers)
    assert dl_response.status_code == 200
    df_downloaded = pd.read_csv(io.BytesIO(dl_response.content))

    assert "Sparse" not in df_downloaded.columns
    assert "Valid" in df_downloaded.columns
    assert "ID" in df_downloaded.columns
    assert len(df_downloaded.columns) == 2


# --------------------------------------------------------------------------
# 4. Downloaded CSV reflects numerical and categorical imputation
# --------------------------------------------------------------------------
def test_04_downloaded_csv_reflects_numerical_and_categorical_imputation():
    headers = _session_headers()
    csv_data = "ID,Num,Cat\n1,10.0,X\n2,20.0,X\n3,NaN,NaN\n"
    files = {"file": ("impute.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")}

    response = client.post(
        "/clean",
        headers=headers,
        files=files,
        data={"threshold": "75.0", "numerical_strategy": "median"}
    )
    assert response.status_code == 200
    dl_response = client.get(response.json()["download_url"], headers=headers)
    df_downloaded = pd.read_csv(io.BytesIO(dl_response.content))

    assert df_downloaded["Num"].isna().sum() == 0
    assert df_downloaded["Cat"].isna().sum() == 0
    assert df_downloaded.loc[2, "Num"] == 15.0
    assert df_downloaded.loc[2, "Cat"] == "X"
    assert len(df_downloaded) == 3


# --------------------------------------------------------------------------
# 5. Downloaded CSV reflects duplicate removal
# --------------------------------------------------------------------------
def test_05_downloaded_csv_reflects_duplicate_removal():
    headers = _session_headers()
    csv_data = "ID,Value\n1,10\n1,10\n1,10\n2,20\n"
    files = {"file": ("dups.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")}

    response = client.post(
        "/clean",
        headers=headers,
        files=files,
        data={"remove_duplicates": "true"}
    )
    assert response.status_code == 200
    assert response.json()["cleaned_rows"] == 2

    dl_response = client.get(response.json()["download_url"], headers=headers)
    df_downloaded = pd.read_csv(io.BytesIO(dl_response.content))
    assert len(df_downloaded) == 2
    assert list(df_downloaded["ID"]) == [1, 2]


# --------------------------------------------------------------------------
# 6. Downloaded CSV reflects configured outlier treatment
# --------------------------------------------------------------------------
def test_06_downloaded_csv_reflects_outlier_treatment():
    headers = _session_headers()
    rows = [f"1,{i}" for i in range(10, 20)] + ["1,1000.0"]
    csv_data = "ID,Metric\n" + "\n".join(rows) + "\n"

    files_cap = {"file": ("outliers.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")}
    res_cap = client.post(
        "/clean",
        headers=headers,
        files=files_cap,
        data={"outlier_treatment": "cap"}
    )
    assert res_cap.status_code == 200
    dl_cap = client.get(res_cap.json()["download_url"], headers=headers)
    df_cap = pd.read_csv(io.StringIO(dl_cap.text))
    assert df_cap["Metric"].max() < 1000.0
    assert len(df_cap) == 11

    files_rem = {"file": ("outliers.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")}
    res_rem = client.post(
        "/clean",
        headers=headers,
        files=files_rem,
        data={"outlier_treatment": "remove"}
    )
    assert res_rem.status_code == 200
    dl_rem = client.get(res_rem.json()["download_url"], headers=headers)
    df_rem = pd.read_csv(io.StringIO(dl_rem.text))
    assert len(df_rem) == 10
    assert df_rem["Metric"].max() <= 19.0


# --------------------------------------------------------------------------
# 7. Downloaded CSV does not contain an unwanted DataFrame index
# --------------------------------------------------------------------------
def test_07_downloaded_csv_does_not_contain_unwanted_dataframe_index():
    headers = _session_headers()
    csv_data = "Alpha,Beta,Gamma\n1,2,3\n4,5,6\n"
    files = {"file": ("test_index.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")}

    response = client.post("/clean", headers=headers, files=files)
    assert response.status_code == 200
    dl_response = client.get(response.json()["download_url"], headers=headers)

    raw_csv = dl_response.content.decode("utf-8-sig")
    first_line = raw_csv.strip().split("\n")[0]
    assert first_line == "Alpha,Beta,Gamma"
    assert "Unnamed: 0" not in first_line

    df_downloaded = pd.read_csv(io.StringIO(raw_csv))
    assert list(df_downloaded.columns) == ["Alpha", "Beta", "Gamma"]
    assert len(df_downloaded.columns) == 3


# --------------------------------------------------------------------------
# 8. Invalid download ID returns HTTP 404
# --------------------------------------------------------------------------
def test_08_invalid_download_id_returns_404():
    headers = _session_headers()
    res = client.get("/clean/download/0123456789abcdef0123456789abcdef", headers=headers)
    assert res.status_code == 404
    assert "not found or has expired" in res.json()["detail"].lower()

    res_traversal = client.get("/clean/download/../../etc/passwd", headers=headers)
    assert res_traversal.status_code == 404

    res_invalid_chars = client.get("/clean/download/bad!id@chars#", headers=headers)
    assert res_invalid_chars.status_code == 404


# --------------------------------------------------------------------------
# 9. Expired download returns HTTP 404
# --------------------------------------------------------------------------
def test_09_expired_download_returns_404():
    owner = issue_session_token()
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    download_id, _, path = save_cleaned_export(
        df,
        original_filename="expired.csv",
        ttl_seconds=0,
        owner_session_id=owner,
    )

    time.sleep(0.02)

    dl_response = client.get(f"/clean/download/{download_id}", headers=_session_headers(owner))
    assert dl_response.status_code == 404
    assert "expired" in dl_response.json()["detail"].lower()
    assert not path.exists()


# --------------------------------------------------------------------------
# 10. Multiple downloads do not overwrite one another
# --------------------------------------------------------------------------
def test_10_multiple_downloads_do_not_overwrite_one_another():
    headers = _session_headers()
    csv1 = "ColA\n100\n200\n"
    csv2 = "ColB\n999\n888\n"

    files1 = {"file": ("data.csv", io.BytesIO(csv1.encode("utf-8")), "text/csv")}
    files2 = {"file": ("data.csv", io.BytesIO(csv2.encode("utf-8")), "text/csv")}

    res1 = client.post("/clean", headers=headers, files=files1)
    res2 = client.post("/clean", headers=headers, files=files2)

    assert res1.status_code == 200
    assert res2.status_code == 200

    id1 = res1.json()["download_id"]
    id2 = res2.json()["download_id"]
    assert id1 != id2

    dl1 = client.get(f"/clean/download/{id1}", headers=headers)
    dl2 = client.get(f"/clean/download/{id2}", headers=headers)

    assert dl1.status_code == 200
    assert dl2.status_code == 200

    df1 = pd.read_csv(io.StringIO(dl1.text))
    df2 = pd.read_csv(io.StringIO(dl2.text))

    assert "ColA" in df1.columns
    assert "ColB" in df2.columns
    assert df1.iloc[0]["ColA"] == 100
    assert df2.iloc[0]["ColB"] == 999


# --------------------------------------------------------------------------
# 11. Existing POST /clean response behavior remains compatible
# --------------------------------------------------------------------------
def test_11_existing_post_clean_response_behavior_remains_compatible():
    headers = _session_headers()
    csv_data = "X,Y\n1,10\n2,20\n"
    files = {"file": ("compat.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")}

    response = client.post("/clean", headers=headers, files=files)
    assert response.status_code == 200
    data = response.json()

    assert isinstance(data["original_rows"], int)
    assert isinstance(data["cleaned_rows"], int)
    assert isinstance(data["original_columns"], int)
    assert isinstance(data["cleaned_columns"], int)
    assert isinstance(data["columns"], list)
    assert isinstance(data["cleaning_report"], dict)

    report = data["cleaning_report"]
    assert "missing_before" in report
    assert "missing_after" in report
    assert "duplicates_removed" in report
    assert "outliers" in report
    assert "converted_date_columns" in report
    assert "numerical_values_filled" in report
    assert "categorical_values_filled" in report


# --------------------------------------------------------------------------
# 12. Temporary exports are cleaned up
# --------------------------------------------------------------------------
def test_12_temporary_exports_are_cleaned_up():
    owner = issue_session_token()
    df = pd.DataFrame({"A": [1, 2]})
    download_id, _, path = save_cleaned_export(
        df,
        original_filename="cleanup_test.csv",
        ttl_seconds=0,
        owner_session_id=owner,
    )

    assert path.exists()

    time.sleep(0.02)
    purged = cleanup_expired_exports(max_age_seconds=0)
    assert purged >= 1
    assert not path.exists()
    assert download_id not in _EXPORTS

    res = client.get(f"/clean/download/{download_id}", headers=_session_headers(owner))
    assert res.status_code == 404


# --------------------------------------------------------------------------
# 13. Empty datasets and zero remaining columns handled safely
# --------------------------------------------------------------------------
def test_13_empty_dataset_and_zero_remaining_columns():
    headers = _session_headers()
    csv_data = "AllNull\nNaN\nNaN\n"
    files = {"file": ("all_null.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")}

    response = client.post("/clean", headers=headers, files=files, data={"threshold": "75.0"})
    assert response.status_code == 200
    data = response.json()
    assert data["cleaned_columns"] == 0

    dl_response = client.get(data["download_url"], headers=headers)
    assert dl_response.status_code == 200


# --------------------------------------------------------------------------
# 14. Cross-session download denial without leaking existence
# --------------------------------------------------------------------------
def test_14_cross_session_download_denied_and_auth_enforced():
    session_a = issue_session_token()
    session_b = issue_session_token()

    csv_data = "Name,Amount\nAlice,100\n"
    res = client.post(
        "/clean",
        headers=_session_headers(session_a),
        files={"file": ("private.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")},
    )
    assert res.status_code == 200
    dl_url = res.json()["download_url"]
    dl_id = res.json()["download_id"]

    # Missing, invalid, and expired session tokens rejected with 401
    assert client.get(dl_url).status_code == 401
    bad_tok = "unissued-download-token-123456"
    bad_res = client.get(dl_url, headers={"X-Session-ID": bad_tok})
    assert bad_res.status_code == 401
    assert bad_tok not in bad_res.text

    exp_tok = register_session_token("expired-download-token-123456", ttl_seconds=0)
    time.sleep(0.02)
    assert client.get(dl_url, headers={"X-Session-ID": exp_tok}).status_code == 401

    # Cross-session access returns identical generic 404 (no ownership oracle)
    cross_res = client.get(dl_url, headers=_session_headers(session_b))
    missing_res = client.get("/clean/download/0123456789abcdef0123456789abcdef", headers=_session_headers(session_b))
    assert cross_res.status_code == 404
    assert cross_res.json()["detail"] == missing_res.json()["detail"]
    assert session_a not in cross_res.text
    assert session_b not in cross_res.text

    with pytest.raises(ExportOwnershipError):
        get_cleaned_export(dl_id, owner_session_id=session_b)

    # Owner can still download successfully
    ok_res = client.get(dl_url, headers=_session_headers(session_a))
    assert ok_res.status_code == 200


# --------------------------------------------------------------------------
# 15. Export capacity limit enforced without evicting active exports
# --------------------------------------------------------------------------
def test_15_export_capacity_limit_enforced_and_returns_503(monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_MAX_EXPORTS", "2")
    session_a = issue_session_token()
    session_b = issue_session_token()
    df = pd.DataFrame({"A": [1]})

    expired_id, _, expired_path = save_cleaned_export(df, ttl_seconds=0, owner_session_id=session_a)
    active_id, _, _ = save_cleaned_export(df, ttl_seconds=60, owner_session_id=session_a)
    time.sleep(0.02)

    # Expired export is purged so a new export fits while active_id remains intact
    second_active, _, _ = save_cleaned_export(df, ttl_seconds=60, owner_session_id=session_b)
    assert not expired_path.exists()
    assert expired_id not in _EXPORTS
    assert active_id in _EXPORTS
    assert second_active in _EXPORTS

    with pytest.raises(ExportCapacityError):
        save_cleaned_export(df, ttl_seconds=60, owner_session_id=session_b)

    # HTTP /clean returns 503 when capacity is full without evicting active exports
    res = client.post(
        "/clean",
        headers=_session_headers(session_b),
        files={"file": ("extra.csv", io.BytesIO(b"A\n1\n"), "text/csv")},
    )
    assert res.status_code == 503
    assert active_id in _EXPORTS
    assert second_active in _EXPORTS


# --------------------------------------------------------------------------
# 16. Restrictive permissions (0700 dir, 0600 files)
# --------------------------------------------------------------------------
@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions not applicable on Windows")
def test_16_restrictive_directory_and_file_permissions():
    owner = issue_session_token()
    df = pd.DataFrame({"Col": ["val"]})
    _, _, path = save_cleaned_export(df, original_filename="perms.csv", owner_session_id=owner)

    dir_mode = stat.S_IMODE(EXPORT_DIR.stat().st_mode)
    file_mode = stat.S_IMODE(path.stat().st_mode)
    assert dir_mode == 0o700
    assert file_mode == 0o600


# --------------------------------------------------------------------------
# 17. Symlink protection and no insecure disk fallback
# --------------------------------------------------------------------------
@pytest.mark.skipif(os.name == "nt", reason="Symlink test requires POSIX environment")
def test_17_symlink_and_unregistered_disk_fallback_blocked(tmp_path):
    owner = issue_session_token()
    secret_file = tmp_path / "secret.csv"
    secret_file.write_text("secret\nvalue\n", encoding="utf-8")

    # 1. Unregistered file placed directly in EXPORT_DIR must NOT be downloadable
    unreg_id = "unregistered_export_id_123456"
    unreg_path = EXPORT_DIR / f"{unreg_id}.csv"
    unreg_path.write_text("leaked\n1\n", encoding="utf-8")
    try:
        res = client.get(f"/clean/download/{unreg_id}", headers=_session_headers(owner))
        assert res.status_code == 404
    finally:
        unreg_path.unlink(missing_ok=True)

    # 2. Symlink inside EXPORT_DIR must be rejected
    sym_id = "symlinked_export_id_12345678"
    sym_path = EXPORT_DIR / f"{sym_id}.csv"
    sym_path.symlink_to(secret_file)
    _EXPORTS[sym_id] = {
        "path": sym_path,
        "filename": "symlink.csv",
        "owner_session_id": owner,
        "created_at": time.time(),
        "ttl": 60,
    }
    try:
        res = client.get(f"/clean/download/{sym_id}", headers=_session_headers(owner))
        assert res.status_code == 404
    finally:
        _EXPORTS.pop(sym_id, None)
        sym_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# 18. CSV formula injection neutralized without corrupting numbers
# --------------------------------------------------------------------------
def test_18_csv_formula_injection_sanitized_preserving_numbers():
    df = pd.DataFrame({
        "=EvilCol": ["=1+1", "+2+2", "-3+3", "@SUM(A1)", "\t=bad", "\r=bad"],
        "Numeric": [-42.5, 0.0, 100.25, -1.0, 5.0, 9.0],
        "NegNumStr": ["-100.25", "+50", "hello", "-cmd", "world", "42"],
    })
    owner = issue_session_token()
    dl_id, _, path = save_cleaned_export(df, original_filename="safe.csv", owner_session_id=owner)
    raw_bytes = path.read_bytes()
    assert raw_bytes.startswith(b"\xef\xbb\xbf")
    raw = raw_bytes.decode("utf-8-sig")

    # Header neutralized
    assert raw.startswith("'=EvilCol,Numeric,NegNumStr")
    # Dangerous text values prefixed with single quote
    assert "'=1+1" in raw
    assert "'+2+2" in raw
    assert "'-3+3" in raw
    assert "'@SUM(A1)" in raw
    assert "'\t=bad" in raw
    assert "'\r=bad" in raw
    assert "'-cmd" in raw
    # Ordinary numeric values & pure numeric strings remain untouched
    assert ",-42.5," in raw
    assert ",-100.25" in raw
    assert ",+50" in raw

    res = client.get(f"/clean/download/{dl_id}", headers=_session_headers(owner))
    assert res.status_code == 200
    assert res.content == raw_bytes
    assert res.content.decode("utf-8-sig") == raw


# --------------------------------------------------------------------------
# 19. Concurrent export creation and cleanup remain safe
# --------------------------------------------------------------------------
def test_19_concurrent_export_creation_and_cleanup(monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_MAX_EXPORTS", "50")
    df = pd.DataFrame({"A": [1, 2]})
    created_ids = []
    errors = []
    lock = threading.Lock()

    def worker(idx):
        try:
            owner = f"session-export-{idx:04d}"
            dl_id, _, path = save_cleaned_export(
                df,
                original_filename=f"f{idx}.csv",
                ttl_seconds=60,
                owner_session_id=owner,
            )
            cleanup_expired_exports()
            assert path.exists()
            with lock:
                created_ids.append(dl_id)
        except Exception as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(created_ids) == 20
    assert len(set(created_ids)) == 20
    assert len(_EXPORTS) == 20


# --------------------------------------------------------------------------
# 20. Orphan cleanup directory scans are throttled while active exports stay safe
# --------------------------------------------------------------------------
def test_20_orphan_cleanup_scan_is_throttled(monkeypatch):
    from pathlib import Path
    import app.export_store as export_store

    fake_clock = {"t": 1000.0}
    monkeypatch.setattr(export_store.time, "monotonic", lambda: fake_clock["t"])

    glob_calls = 0
    original_glob = Path.glob

    def counting_glob(self, pattern):
        nonlocal glob_calls
        if self == EXPORT_DIR and pattern == "*.csv":
            glob_calls += 1
        return original_glob(self, pattern)

    monkeypatch.setattr(Path, "glob", counting_glob)

    owner = issue_session_token()
    df = pd.DataFrame({"A": [1]})
    dl_id, _, path = save_cleaned_export(df, original_filename="throttled.csv", ttl_seconds=60, owner_session_id=owner)
    assert glob_calls == 1  # initial scan ran once on save

    # Repeated downloads inside 30s window must NOT re-scan EXPORT_DIR
    for _ in range(5):
        fake_clock["t"] += 2.0
        got_path, _ = get_cleaned_export(dl_id, owner_session_id=owner)
        assert got_path == path
    assert glob_calls == 1

    # Expired tracked entry is still purged immediately without waiting for directory scan
    exp_id, _, exp_path = save_cleaned_export(df, original_filename="exp.csv", ttl_seconds=0, owner_session_id=owner)
    time.sleep(0.02)
    cleanup_expired_exports()
    assert exp_id not in _EXPORTS
    assert not exp_path.exists()
    assert path.exists()
    assert glob_calls == 1

    # Advancing monotonic clock past 30s triggers exactly one new orphan scan
    fake_clock["t"] += export_store.ORPHAN_CLEANUP_INTERVAL_SECONDS
    get_cleaned_export(dl_id, owner_session_id=owner)
    assert glob_calls == 2
    assert path.exists()


# --------------------------------------------------------------------------
# 21. Concurrent cleanup and owner downloads remain safe
# --------------------------------------------------------------------------
def test_21_concurrent_cleanup_and_download_safety():
    owner = issue_session_token()
    df = pd.DataFrame({"A": [1, 2, 3]})
    dl_id, _, path = save_cleaned_export(df, original_filename="concurrent_dl.csv", ttl_seconds=60, owner_session_id=owner)
    errors = []

    def downloader():
        try:
            for _ in range(10):
                p, _ = get_cleaned_export(dl_id, owner_session_id=owner)
                assert p == path and p.exists()
        except Exception as exc:
            errors.append(exc)

    def cleaner():
        try:
            for i in range(10):
                cleanup_expired_exports(force_orphan_scan=(i % 3 == 0))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=downloader) for _ in range(5)] + [
        threading.Thread(target=cleaner) for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert path.exists()
    assert dl_id in _EXPORTS


# --------------------------------------------------------------------------
# 22. UTF-8 non-ASCII characters (with BOM for Excel/Numbers) survive round-trip
# --------------------------------------------------------------------------
def test_22_utf8_bom_preserves_non_ascii_across_clean_export_and_reupload():
    headers = _session_headers()
    csv_data = (
        "sku_id,item_name,warehouse,stock_qty,unit_cost\n"
        "SKU-1,Café Espresso,North,50,12.50\n"
        "SKU-2,Jalapeño Chai,South,,8.00\n"
        "SKU-3,東京 Green Tea,East,20,15.00\n"
        "SKU-1,Café Espresso,North,50,12.50\n"
        "SKU-4,Naïve Résumé Guide,West,10,9.99\n"
    )
    raw_input = csv_data.encode("utf-8")

    # 1. Inspect preserves UTF-8 strings
    ins_res = client.post(
        "/inspect",
        headers=headers,
        files={"file": ("messy_inventory.csv", io.BytesIO(raw_input), "text/csv")},
    )
    assert ins_res.status_code == 200
    assert ins_res.json()["duplicate_rows"] == 1
    assert ins_res.json()["categorical_analysis"]["item_name"]["most_frequent"] == "Café Espresso"

    # 2. Clean and download cleaned CSV
    clean_res = client.post(
        "/clean",
        headers=headers,
        files={"file": ("messy_inventory.csv", io.BytesIO(raw_input), "text/csv")},
    )
    assert clean_res.status_code == 200
    assert clean_res.json()["cleaned_rows"] == 4
    dl_url = clean_res.json()["download_url"]

    dl_res = client.get(dl_url, headers=headers)
    assert dl_res.status_code == 200
    assert dl_res.headers.get("cache-control") == "no-store"
    assert dl_res.headers.get("x-content-type-options") == "nosniff"
    # Raw export starts with UTF-8 BOM for Excel (macOS/Windows) and Apple Numbers
    assert dl_res.content.startswith(b"\xef\xbb\xbf")

    decoded = dl_res.content.decode("utf-8-sig")
    assert "Café Espresso" in decoded
    assert "Jalapeño Chai" in decoded
    assert "東京 Green Tea" in decoded
    assert "Naïve Résumé Guide" in decoded
    assert "Caf√©" not in decoded
    assert "CafÃ©" not in decoded

    df_out = pd.read_csv(io.BytesIO(dl_res.content))
    assert list(df_out.columns) == ["sku_id", "item_name", "warehouse", "stock_qty", "unit_cost"]
    assert list(df_out["item_name"]) == [
        "Café Espresso",
        "Jalapeño Chai",
        "東京 Green Tea",
        "Naïve Résumé Guide",
    ]

    # 3. Re-uploading the exported UTF-8-BOM CSV preserves clean header (no '\ufeff') & Unicode
    reupload_res = client.post(
        "/inspect",
        headers=headers,
        files={"file": ("messy_inventory_cleaned.csv", io.BytesIO(dl_res.content), "text/csv")},
    )
    assert reupload_res.status_code == 200
    assert reupload_res.json()["column_names"] == ["sku_id", "item_name", "warehouse", "stock_qty", "unit_cost"]
    assert reupload_res.json()["rows"] == 4
    assert reupload_res.json()["duplicate_rows"] == 0

import codecs
import csv
import io
import os
import pandas as pd


DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
DEFAULT_MAX_CSV_ROWS = 100_000
DEFAULT_MAX_CSV_COLUMNS = 100
_CHUNK_SIZE = 64 * 1024  # 64 KiB streaming read chunks

# Control bytes that indicate binary content rather than CSV text
# (excludes \t=0x09, \n=0x0a, \r=0x0d).
_BINARY_CONTROL_BYTES = bytes([0] + list(range(1, 9)) + [11, 12] + list(range(14, 32)))


class UploadValidationError(ValueError):
    """Raised when an uploaded CSV file fails filename, encoding, or structure checks."""

    status_code = 400


class UploadTooLargeError(UploadValidationError):
    """Raised when an uploaded CSV file exceeds the configured byte limit."""

    status_code = 413


def _read_positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
        return value if value > 0 else default
    except ValueError:
        return default


def get_max_upload_bytes() -> int:
    """Return maximum allowed CSV upload size in bytes (default: 10485760)."""
    return _read_positive_int_env("INSIGHTFORGE_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES)


def get_max_csv_rows() -> int:
    """Return maximum allowed CSV data rows (default: 100000)."""
    return _read_positive_int_env("INSIGHTFORGE_MAX_CSV_ROWS", DEFAULT_MAX_CSV_ROWS)


def get_max_csv_columns() -> int:
    """Return maximum allowed CSV columns (default: 100)."""
    return _read_positive_int_env("INSIGHTFORGE_MAX_CSV_COLUMNS", DEFAULT_MAX_CSV_COLUMNS)


def load_dataset(file_path):
    """
    Load a CSV dataset into a Pandas DataFrame.
    """
    df = pd.read_csv(file_path, encoding="latin1")
    return df


def _inspect_raw_stream(file_obj, max_bytes: int) -> str:
    """
    Stream the uploaded file in fixed-size chunks to enforce the actual byte limit
    and reject binary content without copying the whole file into memory.
    Returns the detected text encoding ('utf-8' or 'latin1').
    """
    file_obj.seek(0)
    total_bytes = 0
    utf8_valid = True
    utf8_decoder = codecs.getincrementaldecoder("utf-8")("strict")
    binary_table = bytes.maketrans(b"", b"")

    while True:
        chunk = file_obj.read(_CHUNK_SIZE)
        if not chunk:
            break

        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise UploadTooLargeError(
                f"Uploaded file exceeds the maximum allowed size ({max_bytes} bytes)."
            )

        # Check for NUL or binary control bytes (e.g. XLSX, PDF, PNG, executables)
        if chunk.translate(binary_table, _BINARY_CONTROL_BYTES) != chunk:
            raise UploadValidationError("Invalid CSV file content or encoding.")

        if utf8_valid:
            try:
                utf8_decoder.decode(chunk, final=False)
            except UnicodeDecodeError:
                utf8_valid = False

    if total_bytes == 0:
        raise UploadValidationError("Uploaded CSV file is empty.")

    if utf8_valid:
        try:
            utf8_decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            utf8_valid = False

    file_obj.seek(0)
    # Use utf-8-sig so re-uploaded UTF-8 BOM CSVs (e.g. Excel-compatible exports)
    # do not leave a leading '\ufeff' attached to the first column header.
    return "utf-8-sig" if utf8_valid else "latin1"


def _validate_csv_structure(
    file_obj,
    encoding: str,
    max_rows: int,
    max_columns: int
) -> None:
    """
    Pre-validate CSV header, strict syntax, column count, and row count using csv.reader
    before handing the stream to Pandas.
    """
    file_obj.seek(0)
    text_stream = io.TextIOWrapper(file_obj, encoding=encoding, errors="strict", newline="")
    try:
        reader = csv.reader(text_stream, strict=True)
        header = next(reader, None)
        if header is None or len(header) == 0 or all(not cell.strip() for cell in header):
            raise UploadValidationError("Uploaded CSV file is missing a valid header row.")

        if len(header) > max_columns:
            raise UploadValidationError(
                f"CSV exceeds the maximum allowed column limit ({max_columns})."
            )

        row_count = 0
        for row in reader:
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) > max_columns:
                raise UploadValidationError(
                    f"CSV exceeds the maximum allowed column limit ({max_columns})."
                )
            row_count += 1
            if row_count > max_rows:
                raise UploadValidationError(
                    f"CSV exceeds the maximum allowed row limit ({max_rows})."
                )
    except UploadValidationError:
        raise
    except (csv.Error, UnicodeDecodeError):
        raise UploadValidationError("Invalid or malformed CSV file.")
    finally:
        # Detach without closing the underlying UploadFile stream
        text_stream.detach()
        file_obj.seek(0)


def load_and_validate_uploaded_csv(upload_file) -> pd.DataFrame:
    """
    Validate an uploaded FastAPI UploadFile (filename, actual byte size, binary/encoding
    check, CSV header/syntax, column limit, row limit) and parse it into a DataFrame.

    Raises:
        UploadTooLargeError (status_code=413) if actual content exceeds INSIGHTFORGE_MAX_UPLOAD_BYTES.
        UploadValidationError (status_code=400) for invalid filename, encoding, structure, or limits.
    """
    filename = getattr(upload_file, "filename", None)
    if not isinstance(filename, str) or not filename.strip():
        raise UploadValidationError("A valid CSV filename is required.")

    if not filename.strip().lower().endswith(".csv"):
        raise UploadValidationError("Only CSV files are supported.")

    max_bytes = get_max_upload_bytes()
    max_rows = get_max_csv_rows()
    max_columns = get_max_csv_columns()

    file_obj = upload_file.file
    encoding = _inspect_raw_stream(file_obj, max_bytes=max_bytes)
    _validate_csv_structure(
        file_obj,
        encoding=encoding,
        max_rows=max_rows,
        max_columns=max_columns,
    )

    try:
        df = pd.read_csv(
            file_obj,
            encoding=encoding,
            nrows=max_rows + 1,
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, csv.Error, ValueError):
        raise UploadValidationError("Invalid or malformed CSV file.")

    if len(df.columns) == 0:
        raise UploadValidationError("Uploaded CSV file is missing a valid header row.")

    if len(df.columns) > max_columns:
        raise UploadValidationError(
            f"CSV exceeds the maximum allowed column limit ({max_columns})."
        )

    if len(df) > max_rows:
        raise UploadValidationError(
            f"CSV exceeds the maximum allowed row limit ({max_rows})."
        )

    return df

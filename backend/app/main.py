
import logging
import os
import secrets
import traceback
import urllib.parse
from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import pandas as pd
import numpy as np
import math

from app.inspector import inspect_dataset
from app.cleaner import clean_dataset
from app.agent import analyze_dataset
from app.data_loader import (
    UploadValidationError,
    load_and_validate_uploaded_csv,
)
from app.export_store import (
    ExportCapacityError,
    ExportOwnershipError,
    save_cleaned_export,
    get_cleaned_export,
)
from app.llm_client import (
    SessionCapacityError,
    set_session_config,
    get_session_config,
    clear_session_config,
    verify_provider_connection,
    mask_api_key,
    scrub_secrets,
    generate_session_id,
    validate_session_id,
    issue_session_token,
    register_session_token,
    verify_session_token,
    is_session_issued,
    validate_custom_api_url,
    check_rate_limit,
    check_connection_test_rate_limit,
    get_rate_limit_window_seconds,
    get_session_rate_limit,
    get_inspect_rate_limit,
    get_clean_rate_limit,
    get_download_rate_limit,
    get_analyze_rate_limit,
    get_config_test_ip_rate_limit,
    get_config_test_session_rate_limit,
    reset_connection_test_rate_limits,
)

from app.conversation_store import (
    ConversationCapacityError,
    ConversationOwnershipError,
    create_conversation,
    get_conversation,
    update_conversation
)


logger = logging.getLogger("insightforge.api")
GENERIC_INTERNAL_ERROR_MESSAGE = "An unexpected server error occurred. Please try again later."


app = FastAPI(
    title="InsightForge API",
    version="1.0.0",
    description="API for InsightForge - AI-powered Data Analytics Platform"
)


def _get_or_create_request_id(request: Request) -> str:
    req_id = getattr(request.state, "request_id", None)
    if not req_id:
        req_id = secrets.token_hex(8)
        request.state.request_id = req_id
    return req_id


def _is_sensitive_path(path: str) -> bool:
    return path.startswith("/config/") or path.startswith("/clean/download/")


def _apply_security_headers(headers, path: str, request_id: str | None = None) -> None:
    if request_id:
        headers.setdefault("X-Request-ID", request_id)
    headers.setdefault("X-Content-Type-Options", "nosniff")
    headers.setdefault("Referrer-Policy", "no-referrer")
    if _is_sensitive_path(path):
        headers["Cache-Control"] = "no-store"


def _scrub_multiple(text: str, secrets_list: tuple[str | None, ...] = ()) -> str:
    safe = scrub_secrets(str(text))
    for item in secrets_list:
        if item:
            safe = scrub_secrets(safe, secret=item)
    return safe


def _internal_server_error(
    request: Request,
    exc: Exception,
    secret: str | None = None,
    extra_secrets: tuple[str | None, ...] = (),
) -> JSONResponse:
    """
    Log a scrubbed server-side traceback tagged with request_id and return a
    generic safe HTTP 500 JSON response without leaking internal details or secrets.
    """
    request_id = _get_or_create_request_id(request)
    raw_trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    safe_trace = _scrub_multiple(raw_trace, (secret, *extra_secrets))
    logger.error(
        "Unhandled server error [request_id=%s] method=%s path=%s exc_type=%s\n%s",
        request_id,
        request.method,
        request.url.path,
        type(exc).__name__,
        safe_trace,
    )
    response = JSONResponse(
        status_code=500,
        content={
            "detail": GENERIC_INTERNAL_ERROR_MESSAGE,
            "request_id": request_id,
        },
    )
    _apply_security_headers(response.headers, request.url.path, request_id=request_id)
    return response


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    request_id = secrets.token_hex(8)
    request.state.request_id = request_id
    response = await call_next(request)
    _apply_security_headers(response.headers, request.url.path, request_id=request_id)
    return response


@app.exception_handler(RequestValidationError)
async def safe_validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Return HTTP 422 for malformed JSON/type errors without reflecting raw request
    bodies or sensitive input values (such as api_key or session_id) back to clients.
    """
    request_id = _get_or_create_request_id(request)
    response = JSONResponse(
        status_code=422,
        content={
            "detail": "Invalid request payload. Please verify field types and JSON syntax.",
            "request_id": request_id,
        },
    )
    _apply_security_headers(response.headers, request.url.path, request_id=request_id)
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return _internal_server_error(request, exc)


# --------------------------------------------------
# CORS Configuration & Startup Validation
# --------------------------------------------------

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
ALLOWED_CORS_METHODS = ["GET", "POST", "OPTIONS"]
ALLOWED_CORS_HEADERS = ["Content-Type", "X-Session-ID"]
_LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def parse_and_validate_cors_origins(
    raw_origins: str | None = None,
    is_production: bool | None = None,
    allow_localhost_http: bool | None = None,
) -> list[str]:
    """
    Parse and validate CORS_ORIGINS safely.
    - Rejects wildcard origins ('*' or '*.domain').
    - In production (INSIGHTFORGE_ENV=production|prod), requires explicit HTTPS origins;
      plain HTTP is rejected unless localhost HTTP is explicitly permitted via
      CORS_ALLOW_LOCALHOST_HTTP=true.
    - Rejects malformed origins, credentials, paths, query strings, and fragments.
    """
    if is_production is None:
        is_production = os.environ.get("INSIGHTFORGE_ENV", "development").strip().lower() in (
            "production",
            "prod",
        )
    if allow_localhost_http is None:
        allow_localhost_http = os.environ.get("CORS_ALLOW_LOCALHOST_HTTP", "false").strip().lower() in (
            "true",
            "1",
            "yes",
        )

    source = os.environ.get("CORS_ORIGINS") if raw_origins is None else raw_origins
    if source is None or not source.strip():
        if is_production:
            raise ValueError(
                "CORS_ORIGINS must be explicitly configured with HTTPS origins in production."
            )
        return list(DEFAULT_CORS_ORIGINS)

    validated: list[str] = []
    for entry in source.split(","):
        origin = entry.strip()
        if not origin:
            continue

        if "*" in origin:
            raise ValueError("Wildcard CORS origins are not permitted.")

        parsed = urllib.parse.urlsplit(origin)
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            raise ValueError(f"Unsupported CORS origin scheme for '{origin}'. Use http:// or https://.")

        if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
            raise ValueError("CORS origins must not contain embedded credentials.")

        hostname = parsed.hostname
        if not hostname:
            raise ValueError(f"CORS origin '{origin}' is missing a valid host.")

        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            raise ValueError(
                f"CORS origin '{origin}' must contain only scheme, host, and optional port."
            )

        lowered_host = hostname.lower().strip("[]")
        if scheme == "http" and is_production:
            if not (lowered_host in _LOCALHOST_HOSTS and allow_localhost_http):
                raise ValueError(
                    f"Insecure HTTP CORS origin '{origin}' is not permitted in production."
                )

        normalized = f"{scheme}://{parsed.netloc}"
        if normalized not in validated:
            validated.append(normalized)

    if not validated:
        raise ValueError("CORS_ORIGINS must contain at least one valid origin.")

    return validated


allowed_origins = parse_and_validate_cors_origins()

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=ALLOWED_CORS_METHODS,
    allow_headers=ALLOWED_CORS_HEADERS,
    expose_headers=["Content-Disposition", "X-Request-ID"],
)


# --------------------------------------------------
# Helper: Convert NumPy values into JSON-safe values
# --------------------------------------------------

def make_json_safe(data):

    if isinstance(data, dict):
        return {
            str(key): make_json_safe(value)
            for key, value in data.items()
        }

    elif isinstance(data, (list, tuple)):
        return [make_json_safe(value) for value in data]

    elif isinstance(data, np.ndarray):
        return make_json_safe(data.tolist())

    elif isinstance(data, np.generic):
        return make_json_safe(data.item())

    elif isinstance(data, float) and not math.isfinite(data):
        return None

    return data


# --------------------------------------------------
# Home Endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to InsightForge API!",
        "status": "running"
    }


# --------------------------------------------------
# Health Check Endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# --------------------------------------------------
# AI Provider Configuration Endpoints (BYOK)
# --------------------------------------------------

class ConfigPayload(BaseModel):
    session_id: str | None = None
    provider: str = "ollama"
    api_key: str | None = None
    model: str | None = None
    base_url: str | None = None


def _get_client_ip(request: Request) -> str:
    """
    Return the direct client IP reported by the ASGI server.
    Never blindly trust X-Forwarded-For / X-Real-IP headers in application code;
    configure Uvicorn --proxy-headers --forwarded-allow-ips explicitly when behind a trusted proxy.
    """
    return request.client.host if request.client and request.client.host else "unknown"


def _enforce_rate_limit(identifier: str, max_requests: int, window_seconds: int, message: str) -> None:
    allowed, retry_after = check_rate_limit(
        identifier=identifier,
        max_requests=max_requests,
        window_seconds=window_seconds,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=message,
            headers={"Retry-After": str(retry_after)},
        )


@app.post("/config/session")
async def create_ai_session(request: Request):
    """Generate, register, and issue an authoritative cryptographically random session token."""
    try:
        client_ip = _get_client_ip(request)
        _enforce_rate_limit(
            identifier=f"session:ip:{client_ip}",
            max_requests=get_session_rate_limit(),
            window_seconds=get_rate_limit_window_seconds(),
            message="Too many session creation requests. Please wait before retrying.",
        )
        new_id = issue_session_token()
        return JSONResponse(content={"session_id": new_id})
    except HTTPException:
        raise
    except SessionCapacityError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        return _internal_server_error(request, e)


@app.post("/config/test")
async def test_ai_config(
    request: Request,
    payload: ConfigPayload | None = None,
    x_session_id: str | None = Header(None, alias="X-Session-ID")
):
    target_token = x_session_id or (payload.session_id if payload else None)
    p = payload or ConfigPayload()
    try:
        window_seconds = get_rate_limit_window_seconds()

        # 1. Sliding window rate limit per client IP (default: 20 requests / 60 seconds)
        client_ip = _get_client_ip(request)
        _enforce_rate_limit(
            identifier=f"ip:{client_ip}",
            max_requests=get_config_test_ip_rate_limit(),
            window_seconds=window_seconds,
            message="Too many connection test requests from this IP address. Please wait a minute before retrying.",
        )

        # 2. Extract and enforce valid server-issued session token
        if not target_token:
            raise HTTPException(
                status_code=400,
                detail="A valid server-issued session token is required to test AI configuration."
            )

        try:
            valid_session_id = verify_session_token(target_token)
        except ValueError as e:
            raise HTTPException(
                status_code=400,
                detail=_scrub_multiple(str(e), (p.api_key, target_token)),
            )

        # 3. Sliding window rate limit per session (default: 10 requests / 60 seconds)
        _enforce_rate_limit(
            identifier=f"sess:{valid_session_id}",
            max_requests=get_config_test_session_rate_limit(),
            window_seconds=window_seconds,
            message="Too many connection test requests for this session. Please wait before retrying.",
        )

        result = verify_provider_connection(
            provider=p.provider,
            api_key=p.api_key,
            model=p.model,
            base_url=p.base_url
        )
        if not result.get("success"):
            safe_detail = _scrub_multiple(
                result.get("detail", "Connection test failed."),
                (p.api_key, target_token),
            )
            raise HTTPException(status_code=400, detail=safe_detail)
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except Exception as e:
        return _internal_server_error(request, e, secret=p.api_key, extra_secrets=(target_token,))


@app.post("/config/save")
async def save_ai_config(
    request: Request,
    payload: ConfigPayload | None = None,
    x_session_id: str | None = Header(None, alias="X-Session-ID")
):
    p = payload or ConfigPayload()
    target_token = x_session_id or p.session_id
    try:
        if not target_token:
            raise HTTPException(
                status_code=400,
                detail="A valid server-issued session token is required to save configuration."
            )
        target_session_id = verify_session_token(target_token)
        saved = set_session_config(
            session_id=target_session_id,
            provider=p.provider,
            api_key=p.api_key,
            model=p.model,
            base_url=p.base_url
        )
        return JSONResponse(content={"success": True, "config": saved})
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=_scrub_multiple(str(e), (p.api_key, target_token)),
        )
    except Exception as e:
        return _internal_server_error(request, e, secret=p.api_key, extra_secrets=(target_token,))


@app.post("/config/clear")
async def clear_ai_config(
    request: Request,
    payload: ConfigPayload | None = None,
    x_session_id: str | None = Header(None, alias="X-Session-ID")
):
    target_token = x_session_id or (payload.session_id if payload else None)
    try:
        if not target_token:
            raise HTTPException(status_code=400, detail="session_id is required.")
        valid_id = verify_session_token(target_token)
        cleared = clear_session_config(valid_id)
        return JSONResponse(content={"success": True, "cleared": cleared})
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=_scrub_multiple(str(e), (target_token,)),
        )
    except Exception as e:
        return _internal_server_error(request, e, secret=target_token)


@app.get("/config/current")
async def get_current_ai_config(
    request: Request,
    x_session_id: str | None = Header(None, alias="X-Session-ID")
):
    try:
        if "session_id" in request.query_params:
            raise HTTPException(
                status_code=400,
                detail="Passing session_id as a query parameter is not permitted. Use the X-Session-ID header."
            )

        if not x_session_id:
            raise HTTPException(
                status_code=401,
                detail="A valid server-issued session token is required to retrieve configuration."
            )

        valid_id = verify_session_token(x_session_id)
        cfg = get_session_config(valid_id)

        return JSONResponse(content={
            "session_id": valid_id,
            "provider": cfg.get("provider", "ollama"),
            "model": cfg.get("model"),
            "base_url": cfg.get("base_url"),
            "has_api_key": bool(cfg.get("api_key")),
            "masked_key": mask_api_key(cfg.get("api_key"))
        })
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=401,
            detail=_scrub_multiple(str(e), (x_session_id,)),
        )
    except Exception as e:
        return _internal_server_error(request, e, secret=x_session_id)


# --------------------------------------------------
# Dataset Inspection Endpoint
# --------------------------------------------------

@app.post("/inspect")
async def inspect_file(
    request: Request,
    file: UploadFile = File(...),
    x_session_id: str | None = Header(None, alias="X-Session-ID"),
):

    try:
        if not x_session_id:
            raise HTTPException(
                status_code=401,
                detail="A valid server-issued session token is required to inspect datasets."
            )
        try:
            valid_session_id = verify_session_token(x_session_id)
        except ValueError:
            raise HTTPException(
                status_code=401,
                detail="Invalid or expired session token. Please obtain a valid session from /config/session."
            )

        _enforce_rate_limit(
            identifier=f"inspect:sess:{valid_session_id}",
            max_requests=get_inspect_rate_limit(),
            window_seconds=get_rate_limit_window_seconds(),
            message="Too many dataset inspection requests. Please wait before retrying.",
        )

        df = load_and_validate_uploaded_csv(file)

        report = inspect_dataset(df)

        safe_report = make_json_safe(report)

        return JSONResponse(content=safe_report)

    except HTTPException:
        raise

    except UploadValidationError as e:
        raise HTTPException(
            status_code=e.status_code,
            detail=str(e)
        )

    except Exception as e:
        return _internal_server_error(request, e)

    finally:
        await file.close()


# --------------------------------------------------
# Dataset Cleaning Endpoint
# --------------------------------------------------

@app.post("/clean")
async def clean_file(
    request: Request,
    file: UploadFile = File(...),
    threshold: float = Form(75.0),
    numerical_strategy: str = Form("median"),
    categorical_fallback: str = Form("Unknown"),
    remove_duplicates: bool = Form(True),
    outlier_treatment: str = Form("detect"),
    approved_drop_columns: str | None = Form(None),
    x_session_id: str | None = Header(None, alias="X-Session-ID"),
):

    try:
        if not x_session_id:
            raise HTTPException(
                status_code=401,
                detail="A valid server-issued session token is required to clean datasets."
            )
        try:
            valid_session_id = verify_session_token(x_session_id)
        except ValueError:
            raise HTTPException(
                status_code=401,
                detail="Invalid or expired session token. Please obtain a valid session from /config/session."
            )

        _enforce_rate_limit(
            identifier=f"clean:sess:{valid_session_id}",
            max_requests=get_clean_rate_limit(),
            window_seconds=get_rate_limit_window_seconds(),
            message="Too many dataset cleaning requests. Please wait before retrying.",
        )

        if threshold < 1 or threshold > 100:
            raise HTTPException(
                status_code=400,
                detail="Threshold must be between 1 and 100 inclusive"
            )

        if numerical_strategy not in ["median", "mean"]:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid numerical strategy '{numerical_strategy}'. Must be 'median' or 'mean'."
            )

        if outlier_treatment not in ["detect", "remove", "cap"]:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid outlier treatment '{outlier_treatment}'. Must be 'detect', 'remove', or 'cap'."
            )

        df = load_and_validate_uploaded_csv(file)

        cleaned_df, cleaning_report = clean_dataset(
            df,
            missing_threshold=threshold,
            numerical_strategy=numerical_strategy,
            categorical_fallback=categorical_fallback,
            remove_duplicate_rows=remove_duplicates,
            outlier_treatment=outlier_treatment,
            approved_drop_columns=approved_drop_columns
        )

        download_id, download_filename, _ = save_cleaned_export(
            cleaned_df,
            original_filename=file.filename,
            owner_session_id=valid_session_id,
        )

        response = {
            "original_rows": len(df),
            "cleaned_rows": len(cleaned_df),
            "original_columns": len(df.columns),
            "cleaned_columns": len(cleaned_df.columns),
            "columns": cleaned_df.columns.tolist(),
            "cleaning_report": cleaning_report,
            "download_id": download_id,
            "download_url": f"/clean/download/{download_id}",
            "download_filename": download_filename
        }

        safe_response = make_json_safe(response)

        return JSONResponse(content=safe_response)

    except HTTPException:
        raise

    except ExportCapacityError as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )

    except UploadValidationError as e:
        raise HTTPException(
            status_code=e.status_code,
            detail=str(e)
        )
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=scrub_secrets(str(e))
        )
    except Exception as e:
        return _internal_server_error(request, e)

    finally:
        await file.close()


# --------------------------------------------------
# Cleaned Dataset Download Endpoint
# --------------------------------------------------

@app.get("/clean/download/{download_id}")
async def download_cleaned_file(
    download_id: str,
    x_session_id: str | None = Header(None, alias="X-Session-ID"),
):
    if not x_session_id:
        raise HTTPException(
            status_code=401,
            detail="A valid server-issued session token is required to download cleaned datasets."
        )

    try:
        valid_session_id = verify_session_token(x_session_id)
    except ValueError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session token. Please obtain a valid session from /config/session."
        )

    _enforce_rate_limit(
        identifier=f"download:sess:{valid_session_id}",
        max_requests=get_download_rate_limit(),
        window_seconds=get_rate_limit_window_seconds(),
        message="Too many download requests. Please wait before retrying.",
    )

    try:
        export_path, filename = get_cleaned_export(
            download_id,
            owner_session_id=valid_session_id,
        )
    except (ValueError, KeyError, ExportOwnershipError):
        # Return identical 404 for nonexistent, expired, invalid, or cross-session exports
        # to avoid revealing whether another session owns the download ID.
        raise HTTPException(
            status_code=404,
            detail="Download not found or has expired. Please re-run the cleaning pipeline."
        )

    if not export_path.exists() or export_path.is_symlink():
        raise HTTPException(
            status_code=404,
            detail="Download not found or has expired. Please re-run the cleaning pipeline."
        )

    return FileResponse(
        path=str(export_path),
        media_type="text/csv",
        filename=filename,
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


# --------------------------------------------------
# AI DATA ANALYSIS WITH CONVERSATION MEMORY
# --------------------------------------------------

@app.post("/analyze")
async def analyze_file(
    request: Request,
    question: str = Form(...),
    conversation_id: str | None = Form(None),
    session_id: str | None = Form(None),
    x_session_id: str | None = Header(None, alias="X-Session-ID"),
    file: UploadFile | None = File(None)
):

    if not question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    # Require a valid, server-issued, unexpired session token before accessing
    # datasets, conversations, or AI provider configurations.
    target_token = x_session_id or session_id
    if not target_token:
        raise HTTPException(
            status_code=401,
            detail="A valid server-issued session token is required to analyze datasets."
        )
    try:
        valid_session_id = verify_session_token(target_token)
    except ValueError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session token. Please obtain a valid session from /config/session."
        )

    _enforce_rate_limit(
        identifier=f"analyze:sess:{valid_session_id}",
        max_requests=get_analyze_rate_limit(),
        window_seconds=get_rate_limit_window_seconds(),
        message="Too many analysis requests for this session. Please wait before retrying.",
    )

    session_api_key = None
    try:

        # --------------------------------------------------
        # FIRST REQUEST: Create a new conversation
        # --------------------------------------------------

        if conversation_id is None:

            if file is None:
                raise HTTPException(
                    status_code=400,
                    detail="Upload a CSV file to start a conversation."
                )

            df = load_and_validate_uploaded_csv(file)

            if df.empty:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded dataset is empty."
                )

            # Create conversation owned by the verified session and store dataset.
            conversation_id = create_conversation(df, owner_session_id=valid_session_id)

            conversation = get_conversation(conversation_id, owner_session_id=valid_session_id)

        # --------------------------------------------------
        # FOLLOW-UP REQUEST: Retrieve existing conversation
        # --------------------------------------------------

        else:

            if file is not None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Do not upload another file "
                        "in an existing conversation."
                    )
                )

            try:
                conversation = get_conversation(
                    conversation_id,
                    owner_session_id=valid_session_id
                )

            except ConversationOwnershipError:
                raise HTTPException(
                    status_code=403,
                    detail="Access denied for this conversation."
                )

            except ValueError:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found."
                )

        # --------------------------------------------------
        # RETRIEVE DATASET AND PREVIOUS CONVERSATION HISTORY
        # --------------------------------------------------

        df = conversation["df"]

        conversation_history = conversation["messages"]

        # --------------------------------------------------
        # RUN CONTEXT-AWARE AI ANALYSIS
        # --------------------------------------------------

        session_config = get_session_config(valid_session_id)
        session_api_key = session_config.get("api_key")

        result = analyze_dataset(
            df,
            question,
            conversation_history=conversation_history,
            session_config=session_config
        )

        # --------------------------------------------------
        # SAVE UPDATED CONVERSATION HISTORY
        # --------------------------------------------------

        update_conversation(
            conversation_id,
            result["conversation_history"],
            owner_session_id=valid_session_id
        )

        # Include conversation ID in API response.
        result["conversation_id"] = conversation_id

        # Convert response into JSON-safe values.
        safe_result = make_json_safe(result)

        return JSONResponse(content=safe_result)

    except HTTPException:
        raise

    except ConversationOwnershipError:
        raise HTTPException(
            status_code=403,
            detail="Access denied for this conversation."
        )

    except ConversationCapacityError as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )

    except UploadValidationError as e:
        raise HTTPException(
            status_code=e.status_code,
            detail=str(e)
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=scrub_secrets(str(e), secret=session_api_key)
        )

    except RuntimeError as e:
        raise HTTPException(
            status_code=503,
            detail=scrub_secrets(str(e), secret=session_api_key)
        )

    except Exception as e:
        return _internal_server_error(request, e, secret=session_api_key)

    finally:
        if file is not None:
            await file.close()

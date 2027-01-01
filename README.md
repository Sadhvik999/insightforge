# InsightForge

InsightForge is a full-stack CSV data analytics and exploration workspace. Upload a CSV dataset, inspect its schema and quality, run rule-based data cleaning and export the cleaned CSV, ask natural-language questions (including follow-up questions), and generate interactive Plotly charts — powered either by a local **Ollama** model or your own API key (**BYOK**) for OpenAI-compatible providers.

---

## Project Overview

Working with unfamiliar CSV files usually means switching between notebooks, scripts, and charting tools just to check missing values, clean bad rows, compute grouped metrics, and plot trends. InsightForge brings those steps into one local web application backed by a Python analytics engine:

1. **Upload any CSV dataset** in the React dashboard (the codebase was tested with `Sample - Superstore.csv`, but tool definitions and cleaning rules are generated dynamically from whatever columns your CSV contains).
2. **Inspect & clean** the data with automated missing-value analysis, sentinel replacement, type conversion, deduplication, date standardization, and IQR outlier handling — then download the cleaned CSV.
3. **Ask questions in plain English** about summaries, filters, aggregations, correlations, or charts. Follow-up questions reuse conversation history stored for that conversation ID.
4. **Compute in Python, explain with an LLM.** All statistics, aggregations, filters, correlations, and Plotly figures are computed deterministically by Pandas/NumPy/Plotly tools; the LLM selects approved tools and explains the resulting evidence.

---

## Key Features

Only capabilities implemented in the current repository are listed below:

- **Dataset inspection (`POST /inspect`)**: Row/column counts, column names and dtypes, missing-value counts and missingness intelligence (threshold defaults to `75.0`), duplicate row count, summary statistics (`describe()`), numerical summaries, categorical summaries, and correlation matrix (when at least 2 numeric columns exist).
- **Data Cleaning Studio (`POST /clean` & `GET /clean/download/{download_id}`)**: 11-stage rule-based cleaning pipeline in `backend/app/cleaner.py` covering column name normalization, sentinel/infinite missing-value replacement, safe numeric string conversion (excluding identifier-like columns), missingness analysis, **mandatory** removal of columns with missing percentage `>=` threshold (`1`–`100`, default `75`), optional user-approved additional column drops, empty-row removal, duplicate-row removal (preserving first occurrence), ISO date detection/conversion, numerical (`median`/`mean`) and categorical imputation, IQR outlier detection/removal/capping, structured audit reporting, and tokenized CSV download with TTL expiration.
- **Natural-language CSV analysis & follow-up conversations (`POST /analyze`)**: Coordinated multi-step manager workflow that dynamically builds 7 approved tool schemas from the uploaded dataset's columns and maintains conversation history across follow-up turns via `conversation_id`.
- **Statistical, filtering, grouped, and percentage analysis**: Approved Python tools cover dataset summary, column info, row filtering (`eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `contains`, `in`, `not_in`, `is_null`, `not_null`), grouped or overall aggregation (`mean`, `sum`, `min`, `max`, `count`), group share/percentage of total (`calculate_percentage` for `sum` and `count`), and correlation analysis (`pearson`, `spearman`, `kendall`).
- **Interactive Plotly visualizations**: Generates `bar`, `line`, `histogram`, and `scatter` charts on the backend via Plotly Express, rendered interactively in the dashboard with zoom, pan, hover tooltips, fullscreen modal view, and PNG export (`plotly.js-dist-min`).
- **Multiple LLM providers & BYOK**:
  - **Local Ollama** (default: `http://localhost:11434`, model `qwen2.5:1.5b`, no API key required)
  - **OpenAI** (default base URL `https://api.openai.com/v1`, model `gpt-4o-mini`)
  - **Groq** (default base URL `https://api.groq.com/openai/v1`, model `llama-3.3-70b-versatile`)
  - **OpenRouter** (default base URL `https://openrouter.ai/api/v1`, model `meta-llama/llama-3.3-70b-instruct`)
  - **Custom API** (any OpenAI-compatible `/chat/completions` endpoint with custom base URL, model name, and optional Bearer API key)
- **Session-based provider configuration & security protections**: Server-issued 256-bit session tokens (`secrets.token_hex(32)`), in-memory per-session credential isolation guarded by `threading.RLock`, masked key display (`masked_key`), secret scrubbing on error messages, SSRF URL validation (HTTPS required for remote endpoints; loopback HTTP only when `ALLOW_LOCAL_CUSTOM_API=true`; private/link-local/reserved/multicast/cloud-metadata IPs blocked), disabled HTTP redirects, explicit connect/read timeouts, and sliding-window rate limiting on `POST /config/session`, `POST /config/test`, `POST /inspect`, `POST /clean`, `GET /clean/download/{download_id}`, and `POST /analyze`.

---

## Architecture

InsightForge uses a **single sequential manager loop** (not independent parallel agents). For each analysis request, `run_manager()` iteratively asks the configured LLM to pick one approved Python tool at a time (up to `MAX_TOOL_CALLS = 5`, with at most 1 retry nudge if no tool is called on an analytical or visualization request), executes the tool deterministically in Python, sanitizes raw Plotly figures out of the tool payload before returning evidence to the LLM, and then generates a unified response. When every executed tool is `aggregate_data` or `calculate_percentage`, summaries and key findings are produced deterministically in Python without an extra LLM explanation call.

```mermaid
flowchart LR
    UI["React Dashboard<br/>(Vite + Plotly.js)"]
    API["FastAPI Backend<br/>(backend/app/main.py)"]

    subgraph Cleaning["Data Cleaning & Export Workflow"]
        INS["Inspector<br/>(inspector.py)"]
        CLN["11-Stage Cleaner<br/>(cleaner.py)"]
        EXP["Temporary CSV Export Store<br/>(export_store.py)"]
    end

    subgraph Analysis["Manager / Tool-Calling Workflow"]
        CONV["In-Memory Conversation Store<br/>(conversation_store.py)"]
        AGT["Orchestrator<br/>(agent.py)"]
        MGR["Sequential Manager Loop<br/>(manager.py, max 5 calls)"]
        TOOLS["Python Analysis & Stats Tools<br/>(tools.py, analyzer.py)"]
        VIZ["Plotly Visualizer<br/>(visualizer.py)"]
        RESP["Response Generator<br/>(response_generator.py)"]
    end

    LLM["LLM Client & Session Store<br/>(llm_client.py)"]
    PROV["Ollama or OpenAI-Compatible<br/>BYOK Provider"]

    UI -- "POST /inspect" --> API
    API --> INS --> API

    UI -- "POST /clean" --> API
    API --> CLN --> EXP
    UI -- "GET /clean/download/{id}" --> API
    API --> EXP

    UI -- "POST /config/*" --> API
    API --> LLM

    UI -- "POST /analyze" --> API
    API --> CONV
    API --> AGT
    AGT --> MGR
    MGR -- "Select tools" --> LLM
    LLM <--> PROV
    MGR -- "Execute approved tool" --> TOOLS
    MGR -- "Execute visualize_data" --> VIZ
    AGT --> RESP
    RESP -- "Explain non-aggregate evidence" --> LLM
    RESP --> API
    API -- "JSON summary, findings,<br/>tool_results & Plotly figure" --> UI
```

---

## Technology Stack

Verified directly against `backend/requirements.txt`, `backend/requirements-dev.txt`, `frontend/package.json`, and source imports:

- **Frontend**: React `19.3.1`, Vite `8.3.6`, JavaScript (ES modules), Plotly (`plotly.js-dist-min` `4.3.0`, `react-plotly.js` `4.1.0`), `lucide-react` `1.73.0`, ESLint `10.14.0`
- **Backend**: Python (`3.14.6` in the verified environment), FastAPI `0.162.2`, Uvicorn `0.54.0`, Pydantic `2.14.3`, `python-multipart` `0.0.33`, Pandas `3.1.0`, NumPy `2.5.4`, Plotly `7.1.0`, Requests `2.34.2`
- **LLM Integration**: Local Ollama REST API (`/api/chat`, `/api/tags`) and OpenAI-compatible HTTP APIs (`/chat/completions`, `/models`) via `requests`
- **Testing**: `pytest` `9.2.0` + `httpx` `0.28.1` (FastAPI `TestClient`) on the backend; Node.js built-in test runner (`node --test`) on the frontend

---

## Project Structure

```text
insightforge/
├── .env.example                 # Environment variable template (never commit .env)
├── .gitignore                   # Ignore rules for caches, venvs, secrets, exports, builds
├── pytest.ini                   # Pytest config (testpaths = backend/tests, pythonpath = backend)
├── README.md
├── backend/
│   ├── requirements.txt         # Pinned backend runtime dependencies (26 packages)
│   ├── requirements-dev.txt     # Runtime + pinned test dependencies (pytest, httpx)
│   ├── app/
│   │   ├── main.py              # FastAPI app, CORS, and all HTTP routes
│   │   ├── agent.py             # Dynamic tool creation, tool execution, analyze_dataset()
│   │   ├── manager.py           # Sequential manager loop, intent detection, payload sanitization
│   │   ├── response_generator.py# Deterministic aggregation text + LLM-grounded explanations
│   │   ├── llm_client.py        # Session tokens, SSRF validation, rate limits, provider client
│   │   ├── cleaner.py           # 11-stage rule-based data cleaning engine
│   │   ├── inspector.py         # Dataset profiling & inspection report
│   │   ├── analyzer.py          # Numerical, categorical, grouped, and correlation analysis
│   │   ├── tools.py             # Summary, column info, filtering, and aggregation tools
│   │   ├── visualizer.py        # Plotly Express chart builder (bar, line, histogram, scatter)
│   │   ├── export_store.py      # Temporary cleaned CSV storage with TTL expiration
│   │   ├── conversation_store.py# In-memory conversation history and dataset store
│   │   └── data_loader.py       # CSV loading utility
│   └── tests/                   # Backend pytest test suite (12 test modules + conftest.py)
├── experiments/
│   └── 01_data_exploration.ipynb# Standalone exploration notebook (requires Jupyter + Matplotlib)
└── frontend/
    ├── package.json             # Frontend scripts and dependencies
    ├── vite.config.js           # Vite configuration
    ├── eslint.config.js         # ESLint configuration
    └── src/
        ├── App.jsx              # Root layout, tabs, session initialization
        ├── index.css            # Design tokens and base styles
        ├── App.css              # Component and layout styles
        ├── api/                 # API client (client.js) and Node tests (client.test.js)
        ├── components/          # Sidebar, Header, UploadZone, StatCard, DataPreview,
        │                        # AnalystPanel, VisualizationPanel, PlotlyChart,
        │                        # DataCleaningPanel, SettingsPanel
        └── utils/               # CSV parsing helper (csvParser.js)
```

---

## Installation and Local Setup (macOS / Linux)

### Prerequisites

- Python 3.11+ (verified with Python `3.14.6`)
- Node.js 18+ and npm (verified with Node `v25.2.1`, npm `11.6.2`)
- Optional: [Ollama](https://ollama.com) for free local inference (default model: `qwen2.5:1.5b`)

### 1. Clone the repository

```bash
git clone https://github.com/Sadhvik999/insightforge.git
cd insightforge
```

### 2. Create and activate a Python virtual environment

```bash
python3 -m venv backend/venv
source backend/venv/bin/activate
```

### 3. Install backend dependencies

For running the API only:

```bash
pip install --upgrade pip
pip install -r backend/requirements.txt
```

To also run backend tests (`pytest`, `httpx`), install `requirements-dev.txt` instead:

```bash
pip install --upgrade pip
pip install -r backend/requirements-dev.txt
```

*(Optional: `experiments/01_data_exploration.ipynb` uses Jupyter and `matplotlib`, which are intentionally excluded from the backend runtime requirements. Install them separately if you want to run the notebook.)*

### 4. Configure environment variables using `.env.example`

Copy `.env.example` to `.env` (which is ignored by Git — **never commit `.env` or real API keys**):

```bash
cp .env.example .env
```

Environment variables actually read by `backend/app/`:

| Variable | Default | Where Read | Purpose |
| --- | --- | --- | --- |
| `INSIGHTFORGE_ENV` | `development` | `main.py` | Set to `production` to enforce explicit HTTPS `CORS_ORIGINS` |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000` | `main.py` | Comma-separated allowed CORS origins (no wildcards; HTTPS required in production) |
| `CORS_ALLOW_LOCALHOST_HTTP` | `false` | `main.py` | Explicitly allow localhost HTTP CORS origins in production mode |
| `DEFAULT_AI_PROVIDER` | `ollama` | `llm_client.py` | Default provider for unconfigured sessions |
| `ALLOW_LOCAL_CUSTOM_API` | `false` | `llm_client.py` | Set to `true` to permit loopback HTTP endpoints for local **Ollama** and **Custom API** only (named cloud providers always reject loopback) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | `llm_client.py` | Default Ollama base URL |
| `DEFAULT_OLLAMA_MODEL` | `qwen2.5:1.5b` | `llm_client.py` | Default Ollama model |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | `llm_client.py` | Default OpenAI base URL |
| `DEFAULT_OPENAI_MODEL` | `gpt-4o-mini` | `llm_client.py` | Default OpenAI model |
| `INSIGHTFORGE_SESSION_TTL` | `3600` | `llm_client.py` | Session inactivity TTL in seconds |
| `INSIGHTFORGE_MAX_SESSIONS` | `1000` | `llm_client.py` | Maximum active in-memory sessions |
| `INSIGHTFORGE_MAX_RATE_LIMIT_KEYS` | `10000` | `llm_client.py` | Maximum tracked keys in `_TEST_RATE_LIMITS` after pruning |
| `INSIGHTFORGE_RATE_LIMIT_WINDOW_SECONDS` | `60` | `llm_client.py` | Sliding window duration (seconds) for API rate limits |
| `INSIGHTFORGE_SESSION_RATE_LIMIT` | `10` | `llm_client.py` | Max `POST /config/session` requests per IP per window |
| `INSIGHTFORGE_INSPECT_RATE_LIMIT` | `20` | `llm_client.py` | Max `POST /inspect` requests per verified session per window |
| `INSIGHTFORGE_CLEAN_RATE_LIMIT` | `10` | `llm_client.py` | Max `POST /clean` requests per verified session per window |
| `INSIGHTFORGE_DOWNLOAD_RATE_LIMIT` | `30` | `llm_client.py` | Max `GET /clean/download/{download_id}` requests per verified session per window |
| `INSIGHTFORGE_ANALYZE_RATE_LIMIT` | `15` | `llm_client.py` | Max `POST /analyze` requests per verified session per window |
| `INSIGHTFORGE_CONFIG_TEST_IP_RATE_LIMIT` | `20` | `llm_client.py` | Max `POST /config/test` requests per IP per window |
| `INSIGHTFORGE_CONFIG_TEST_SESSION_RATE_LIMIT` | `10` | `llm_client.py` | Max `POST /config/test` requests per verified session per window |
| `INSIGHTFORGE_CONVERSATION_TTL` | `3600` | `conversation_store.py` | Conversation inactivity TTL in seconds |
| `INSIGHTFORGE_MAX_CONVERSATIONS` | `200` | `conversation_store.py` | Maximum active in-memory conversations |
| `INSIGHTFORGE_MAX_UPLOAD_BYTES` | `10485760` | `data_loader.py` | Maximum uploaded CSV file size in bytes (10 MB) |
| `INSIGHTFORGE_MAX_CSV_ROWS` | `100000` | `data_loader.py` | Maximum allowed data rows in an uploaded CSV |
| `INSIGHTFORGE_MAX_CSV_COLUMNS` | `100` | `data_loader.py` | Maximum allowed columns in an uploaded CSV |
| `INSIGHTFORGE_EXPORT_TTL` | `3600` | `export_store.py` | Lifetime (seconds) of temporary cleaned CSV exports |
| `INSIGHTFORGE_MAX_EXPORTS` | `200` | `export_store.py` | Maximum active temporary cleaned CSV exports |
| `INSIGHTFORGE_EXPORT_DIR` | `<system temp>/insightforge_clean_exports` | `export_store.py` | Directory for temporary cleaned CSV files |

Frontend environment variable (read by `frontend/src/api/client.js`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Backend API base URL |

> **Important:** The backend does not use `python-dotenv`, so `.env` is **not** loaded automatically by Python. Export variables into your shell before starting Uvicorn (for example `set -a && source .env && set +a`), or pass them inline. Frontend `VITE_*` variables are read by Vite from the shell or `frontend/.env` (not the repository root `.env`).

### 5. Start the FastAPI backend

From the `backend/` directory (with your virtual environment activated):

```bash
cd backend
set -a && source ../.env && set +a   # optional, if using a .env file
ALLOW_LOCAL_CUSTOM_API=true uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Remove `ALLOW_LOCAL_CUSTOM_API=true` (keep it `false`) in non-local/production deployments where loopback access should remain blocked.
- The backend runs at `http://127.0.0.1:8000`. Interactive FastAPI docs are available at `http://127.0.0.1:8000/docs`.

### 6. Install frontend dependencies

Open a second terminal from the repository root:

```bash
cd frontend
npm install
```

### 7. Start the Vite frontend

```bash
npm run dev
```

### 8. Access the application

Open the local Vite URL printed in the terminal (default: `http://localhost:5173`).

### Configuring Ollama (Default Local Provider)

1. Install and start Ollama on your machine.
2. Pull the default model:
   ```bash
   ollama pull qwen2.5:1.5b
   ```
3. Ensure Ollama is running on `http://localhost:11434`.
4. Start the InsightForge backend with `ALLOW_LOCAL_CUSTOM_API=true`.
5. No API key is needed. You can verify connectivity in **Settings → Test Connection**.

### Configuring a BYOK Provider (OpenAI, Groq, OpenRouter, or Custom API)

1. Open the **Settings** tab in the dashboard.
2. Choose **OpenAI**, **Groq Cloud**, **OpenRouter**, or **Custom API (OpenAI Compatible Endpoint)**.
3. Enter the **API Base URL** (pre-filled for OpenAI, Groq, and OpenRouter), **Model Name**, and your personal **API Key** (optional for Custom API endpoints that do not require auth).
4. Click **Test Connection** to verify reachability without saving credentials.
5. Click **Save Configuration** to store the configuration in backend session memory for your current session token. Keys are cleared from the input state after saving and shown only as masked values.
6. Use **Clear Configuration** to remove the session's credentials from backend memory and invalidate the session token.

---

## API Reference

All routes are defined in `backend/app/main.py`.

- **Session transport**: Send the server-issued token via the `X-Session-ID` header. `GET /config/current` explicitly rejects `?session_id=` query parameters (`400`). Legacy JSON body / `FormData` `session_id` fallbacks are retained only on `POST /config/test`, `POST /config/save`, `POST /config/clear`, and `POST /analyze` for compatibility.
- **CSV upload validation & encoding**: `/inspect`, `/clean`, and `/analyze` share `load_and_validate_uploaded_csv()`. Streams are validated in 64 KiB chunks against `INSIGHTFORGE_MAX_UPLOAD_BYTES` (default `10485760` bytes / 10 MB → HTTP `413`), rejected if binary/control bytes are detected, decoded as **UTF-8 first (`utf-8-sig`, transparently stripping any UTF-8 BOM on re-uploaded exports) with automatic Latin-1 fallback**, strictly pre-validated with `csv.reader(..., strict=True)` against `INSIGHTFORGE_MAX_CSV_COLUMNS` (default `100` → HTTP `400`) and `INSIGHTFORGE_MAX_CSV_ROWS` (default `100000` → HTTP `400`), and parsed with `pd.read_csv(..., nrows=max_rows + 1)`. Cleaned CSV exports are written with UTF-8 BOM (`utf-8-sig`) so non-ASCII characters open reliably in spreadsheet apps such as Excel and Numbers and round-trip cleanly on re-upload.
- **Error sanitization & headers**: All responses carry `X-Request-ID`, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: no-referrer`; `/config/*` and `/clean/download/*` also set `Cache-Control: no-store`. Malformed JSON/type errors (`422`) never reflect raw request values, and unexpected errors (`500`) return a generic message plus `request_id` with scrubbed server-side tracebacks.

### `ConfigPayload` (JSON request model for `/config/test`, `/config/save`, `/config/clear`)

```json
{
  "session_id": "string | null (optional if X-Session-ID header is sent)",
  "provider": "string (default: \"ollama\"; supports ollama, openai, openai_compatible, groq, openrouter, custom, custom_api)",
  "api_key": "string | null",
  "model": "string | null",
  "base_url": "string | null"
}
```

### Health & Info

| Method & Path | Purpose | Response |
| --- | --- | --- |
| `GET /` | Service banner | `200`: `{"message": "Welcome to InsightForge API!", "status": "running"}` |
| `GET /health` | Health check | `200`: `{"status": "healthy"}` |

### AI Provider Configuration (BYOK)

| Method & Path | Input | Response & Errors |
| --- | --- | --- |
| `POST /config/session` | None. Rate-limited per client IP (`INSIGHTFORGE_SESSION_RATE_LIMIT`, default `10/60s`). | `200`: `{"session_id": "<64-char hex token>"}` <br> `429`: IP rate limit exceeded (with `Retry-After`) <br> `503`: session capacity reached (`INSIGHTFORGE_MAX_SESSIONS`) <br> `500`: generic sanitized error with `request_id` |
| `POST /config/test` | Header `X-Session-ID` (or `session_id` in JSON) + `ConfigPayload`. Does **not** save credentials. Rate-limited to `20/60s` per client IP and `10/60s` per session. Rejects credentials, query params, and fragments in `base_url`. | `200`: `{"success": true, "message": "..."}` (safe provider-only message; omits URL, path, IP, and credentials) <br> `400`: missing/invalid/expired token, URL/SSRF failure, or sanitized provider failure <br> `422`: sanitized validation error <br> `429`: rate limit exceeded (with `Retry-After`) <br> `500`: generic sanitized error with `request_id` |
| `POST /config/save` | Header `X-Session-ID` (or `session_id` in JSON) + `ConfigPayload`. Validates and normalizes `base_url` (lowercases scheme/host, omits default ports `80`/`443`, strips trailing slashes, rejects credentials/query/fragment). | `200`: `{"success": true, "config": {"session_id", "provider", "model", "base_url", "has_api_key", "masked_key"}}` <br> `400`: missing/invalid/expired token or invalid provider settings <br> `422`: sanitized validation error <br> `500`: generic sanitized error with `request_id` |
| `POST /config/clear` | Header `X-Session-ID` (or `session_id` in JSON `ConfigPayload`) | `200`: `{"success": true, "cleared": true \| false}` (removes credentials and invalidates the issued token) <br> `400`: missing/invalid/expired token <br> `422`: sanitized validation error <br> `500`: generic sanitized error with `request_id` |
| `GET /config/current` | Header `X-Session-ID` (required; `?session_id=` query parameter is rejected with `400`). | `200`: `{"session_id", "provider", "model", "base_url", "has_api_key", "masked_key"}` <br> `400`: query-param `session_id` supplied <br> `401`: missing, invalid, or expired token <br> `500`: generic sanitized error with `request_id` |

### Dataset Inspection & Cleaning

| Method & Path | Input | Response & Errors |
| --- | --- | --- |
| `POST /inspect` | Header `X-Session-ID` (required) + `multipart/form-data`: `file` (required `.csv`). Per-session rate limit (`INSIGHTFORGE_INSPECT_RATE_LIMIT`, default `20/60s`). | `200`: JSON-safe report with `rows`, `columns`, `column_names`, `data_types`, `missing_values`, `missing_value_intelligence`, `duplicate_rows`, `statistics`, `numerical_analysis`, `categorical_analysis`, `correlation_analysis` <br> `400`: non-CSV, empty, binary, malformed CSV, or row/column limit exceeded <br> `401`: missing, invalid, or expired session token <br> `413`: file exceeds `INSIGHTFORGE_MAX_UPLOAD_BYTES` <br> `429`: rate limit exceeded (with `Retry-After`) <br> `500`: generic sanitized error with `request_id` |
| `POST /clean` | Header `X-Session-ID` (required) + `multipart/form-data`: `file` (required `.csv`), `threshold` (`float`, default `75.0`, must be `1`–`100`), `numerical_strategy` (`"median"` \| `"mean"`, default `"median"`), `categorical_fallback` (`str`, default `"Unknown"`), `remove_duplicates` (`bool`, default `true`), `outlier_treatment` (`"detect"` \| `"remove"` \| `"cap"`, default `"detect"`), `approved_drop_columns` (optional `str`, JSON list or comma-separated). Per-session rate limit (`INSIGHTFORGE_CLEAN_RATE_LIMIT`, default `10/60s`). | `200`: `original_rows`, `cleaned_rows`, `original_columns`, `cleaned_columns`, `columns`, `cleaning_report`, `download_id`, `download_url`, `download_filename` <br> `400`: invalid file, threshold, strategy, treatment, column names, or row/column limit exceeded <br> `401`: missing, invalid, or expired session token <br> `413`: file exceeds `INSIGHTFORGE_MAX_UPLOAD_BYTES` <br> `429`: rate limit exceeded (with `Retry-After`) <br> `503`: export capacity reached (`INSIGHTFORGE_MAX_EXPORTS`) <br> `500`: generic sanitized error with `request_id` |
| `GET /clean/download/{download_id}` | Header `X-Session-ID` (required) + path param `download_id` (16–64 chars `[a-zA-Z0-9_-]`). Per-session rate limit (`INSIGHTFORGE_DOWNLOAD_RATE_LIMIT`, default `30/60s`). Ownership verified against creating session. | `200`: `text/csv` `FileResponse` with `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and formula-injection neutralization <br> `401`: missing, invalid, or expired session token <br> `404`: uniform generic response for invalid, nonexistent, expired, or cross-session exports <br> `429`: rate limit exceeded (with `Retry-After`) |

### AI Analysis

| Method & Path | Input | Response & Errors |
| --- | --- | --- |
| `POST /analyze` | Header `X-Session-ID` (required; `session_id` form fallback supported) + `multipart/form-data`: `question` (required non-empty `str`), `file` (required `.csv` on first turn; forbidden on follow-ups), `conversation_id` (optional `str` for follow-ups). Per-session rate limit (`INSIGHTFORGE_ANALYZE_RATE_LIMIT`, default `15/60s`). | `200`: `question`, `selected_tool`, `arguments`, `summary`, `key_findings`, `results` (populated only for single-tool calls; otherwise `null`), `tool_results` (includes Plotly figure JSON for `visualize_data`), `tool_calls_count`, `stop_reason`, `conversation_history`, `conversation_id` <br> `400`: empty question, missing/invalid CSV, empty CSV, uploading a file with an existing `conversation_id`, row/column limit exceeded, or analysis `ValueError` <br> `401`: missing, invalid, or expired session token (**no** fallback to default Ollama) <br> `403`: cross-session conversation access denied <br> `404`: unknown or expired `conversation_id` <br> `413`: file exceeds `INSIGHTFORGE_MAX_UPLOAD_BYTES` <br> `429`: rate limit exceeded (with `Retry-After`) <br> `503`: conversation capacity reached (`INSIGHTFORGE_MAX_CONVERSATIONS`) or LLM provider error <br> `500`: generic sanitized error with `request_id` |

---

## Testing

### Backend tests (`pytest`)

Requires `backend/requirements-dev.txt`. Run from the repository root (`pytest.ini` sets `testpaths = backend/tests` and `pythonpath = backend`):

```bash
backend/venv/bin/pytest -q
```

Verified result (**without** a live local Ollama server running): **415 passed, 1 skipped, 1 warning** (`StarletteDeprecationWarning` about `httpx`/`httpx2`) in 11.58s. Normal `pytest` runs mock outbound HTTP requests and do not require Ollama to be installed or running.

An optional live Ollama integration test (`backend/tests/test_tool_call.py::test_tool_call_live_ollama`, marked `@pytest.mark.integration`) is skipped by default. To run it against a local Ollama server with `qwen2.5:1.5b`:

```bash
INSIGHTFORGE_RUN_LIVE_LLM_TESTS=1 backend/venv/bin/pytest -m integration -q
```

### Frontend tests, lint, and production build

Run from the repository root (or inside `frontend/` without `--prefix frontend`):

```bash
npm --prefix frontend test
npm --prefix frontend run lint
npm --prefix frontend run build
```

Verified results:
- `npm --prefix frontend test`: **43 passed, 0 failed** (`node --test src/api/client.test.js src/utils/suggestedQuestions.test.js`)
- `npm --prefix frontend run lint`: **passed** (0 errors, 0 warnings)
- `npm --prefix frontend run build`: **passed** (emits a Vite chunk-size warning because `plotly.js-dist-min` is bundled into the main JS chunk)

---

## Security and Limitations

This repository is intended for local use, single-worker demos, and portfolio/code review. It is **not** a horizontally scaled multi-tenant SaaS service. Current protections and known limitations:

- **Session-based authentication & lifecycle**: `POST /config/session` issues 256-bit random tokens stored in memory (`_ISSUED_SESSIONS`, `_USER_SESSIONS`) with a 1-hour (`3600s`) inactivity TTL and capacity cap (`INSIGHTFORGE_MAX_SESSIONS=1000`). Session creation is rate-limited per IP (`INSIGHTFORGE_SESSION_RATE_LIMIT=10/60s`). `/config/*`, `/inspect`, `/clean`, `/clean/download/{download_id}`, and `/analyze` all enforce valid server-issued tokens (`400` on `/config/*`, `401` on dataset/analysis/download endpoints).
- **No browser/disk persistence for API keys**: The frontend never writes API keys to `localStorage`, `sessionStorage`, or cookies, and clears the raw input after saving. The backend holds keys only in process memory, scrubs secrets/headers/session tokens from logs and errors, returns only `masked_key` (`••••••••<last4>`), and omits URLs/IPs/paths/query params from provider success and error responses.
- **Base URL validation & normalization**: `resolve_and_pin_endpoint()` rejects embedded credentials, query parameters, fragments (including empty trailing `?`/`#`), unsupported schemes, invalid ports, IPv6 zone IDs, and known cloud metadata endpoints. Accepted URLs are normalized canonically (lowercased scheme/host, default ports `80`/`443` removed, trailing slashes stripped, legitimate path prefixes preserved).
- **HTTPS & local endpoint policy**: Remote provider URLs must use `https://`. Plain `http://` loopback endpoints (`localhost`, `127.0.0.1`, `::1`, `*.localhost`) are disabled by default (`ALLOW_LOCAL_CUSTOM_API=false`) and permitted only for **Ollama** and **Custom API** when `ALLOW_LOCAL_CUSTOM_API=true`. Named cloud providers (`openai`, `openai_compatible`, `groq`, `openrouter`) **always** reject loopback destinations (`allow_local=False`).
- **Redirects, SSRF & DNS rebinding protection (IP pinning)**: Outbound provider requests disable redirects (`allow_redirects=False` plus `_NoRedirectSession`), reject 3xx responses, ignore environment proxy variables (`trust_env=False`), enforce TLS verification (`verify=True`), set explicit connect/read timeouts, and reject private, loopback (when disallowed), link-local, multicast, reserved, unspecified, non-global (e.g., CGNAT `100.64.0.0/10`), IPv4-mapped restricted IPv6, and cloud-metadata addresses. `resolve_and_pin_endpoint()` resolves hostnames via `socket.getaddrinfo(..., proto=socket.IPPROTO_TCP)` and rejects mixed public + restricted DNS responses; `_PinnedDNSHTTPAdapter` connects TCP sockets directly to the validated IP literals without re-resolving DNS while preserving the original hostname for `Host`, TLS SNI, and OpenSSL certificate verification.
- **CORS & response headers**: `parse_and_validate_cors_origins()` validates `CORS_ORIGINS` at startup, rejects wildcard origins in all modes, and enforces explicit HTTPS origins when `INSIGHTFORGE_ENV=production` (unless `CORS_ALLOW_LOCALHOST_HTTP=true` is explicitly set for localhost testing). `allow_credentials=False`, methods are limited to `GET`, `POST`, `OPTIONS`, and headers to `Content-Type`, `X-Session-ID`. Global responses set `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `X-Request-ID`; `/config/*` and `/clean/download/*` set `Cache-Control: no-store`.
- **Rate limiting & capacity caps**: Shared sliding-window rate limiter (`check_rate_limit()`) protects session creation, config test (IP + session), inspect, clean, download, and analyze endpoints, returning `429` with `Retry-After` and bounding tracked keys via `INSIGHTFORGE_MAX_RATE_LIMIT_KEYS=10000`. Note that exhausting global capacity caps can temporarily reject new legitimate callers until windows/TTLs expire.
- **Conversation ownership & lifecycle**: Conversations store `owner_session_id`, `created_at`, `last_active`, and `ttl` under a re-entrant lock. `POST /analyze` verifies ownership (`403` on cross-session access), refreshes `last_active` on verified access/updates, purges expired conversations on access/creation, and enforces `INSIGHTFORGE_MAX_CONVERSATIONS=200` (`503` when full) without evicting active conversations.
- **Temporary cleaned CSV exports**: Cleaned files are stored in `INSIGHTFORGE_EXPORT_DIR` (default: `<tempdir>/insightforge_clean_exports`, mode `0700`) with mode `0600` (`O_CREAT | O_EXCL | O_NOFOLLOW`), constant-time ownership verification, spreadsheet formula-injection neutralization, TTL (`INSIGHTFORGE_EXPORT_TTL=3600`), and capacity limit (`INSIGHTFORGE_MAX_EXPORTS=200`). Tracked expired entries purge immediately on access/save; disk orphan/symlink directory scans are throttled to at most once every 30 seconds.
- **CSV encoding & parsing**: Uploaded CSVs are validated for actual byte size, binary/control bytes, and strict syntax/row/column limits, then decoded as **UTF-8 first (`utf-8-sig`, stripping any BOM on re-uploaded files) with Latin-1 fallback**. Cleaned CSV exports are encoded as UTF-8 with BOM (`utf-8-sig`) to preserve non-ASCII characters across spreadsheet apps (Excel, Numbers) and re-uploads. Large dense CSVs still expand in memory when stored as DataFrames in `CONVERSATIONS`.

---

## Deployment Guidance

- **Single Uvicorn worker only**: Sessions, BYOK credentials, rate-limit buckets, conversations, and export metadata are stored in **process-local memory**. Launch the backend with **one worker** (`uvicorn app.main:app --workers 1 --host 0.0.0.0 --port 8000`). Running multiple workers or replicas breaks session sharing and multiplies per-IP rate limits unless you migrate state to shared storage (e.g., Redis and object storage).
- **Production environment settings**:
  - `INSIGHTFORGE_ENV=production`
  - `CORS_ORIGINS=https://your-frontend.example.com` (explicit HTTPS origins; no wildcards)
  - `CORS_ALLOW_LOCALHOST_HTTP=false`
  - `ALLOW_LOCAL_CUSTOM_API=false`
  - Terminate HTTPS/TLS and set `Strict-Transport-Security` (and frontend CSP/frame headers) at your reverse proxy or frontend host.
- **Reverse proxy & client IP handling**: Application code uses `request.client.host` and never blindly trusts `X-Forwarded-For` / `X-Real-IP`. When running behind a trusted reverse proxy, pass explicit flags to Uvicorn:
  ```bash
  uvicorn app.main:app --workers 1 --proxy-headers --forwarded-allow-ips=<trusted-proxy-ip>
  ```
- **Local Ollama cannot be reached by a hosted backend**: Ollama inference runs on the backend host's loopback interface (`http://localhost:11434`). A cloud-hosted backend cannot access a user's personal local Ollama server; hosted users must configure a public HTTPS BYOK provider (OpenAI, Groq, OpenRouter, or an HTTPS Custom API endpoint).
- **Outbound proxy & container networking**: Because `trust_env=False` ignores `HTTP_PROXY`/`HTTPS_PROXY` on provider calls, outbound proxies must be routed transparently at the network layer. Private container bridge IPs (e.g., `172.17.x.x`) are blocked by SSRF rules; pair DNS pinning with egress firewall rules blocking private and cloud-metadata subnets as defense in depth.
- **Edge protection**: Because `POST /config/session` is anonymous (IP rate-limited only), public internet deployments should sit behind an API gateway, CDN/WAF rate limiting, and bot protection.

---

## Roadmap

The items below are **planned future improvements** (not yet implemented):

- Persistent/shared session, rate-limit, conversation, and export storage (e.g., Redis + object storage) for multi-worker/horizontal deployments.
- Code-splitting the frontend bundle to reduce the `plotly.js-dist-min` chunk size warning.
- Background scheduled cleanup for expired sessions, conversations, and temporary CSV exports (currently request-triggered with 30s orphan-scan throttling).
- React DOM component tests (e.g., jsdom/Testing Library) for Settings, Cleaning, and Upload panel interactions.
- Deployment configuration (containerization, reverse-proxy HTTPS setup, and CI workflow).

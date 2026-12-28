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
- **Natural-language CSV analysis & follow-up conversations (`POST /analyze`)**: Coordinated multi-step manager workflow that dynamically builds 6 approved tool schemas from the uploaded dataset's columns and maintains conversation history across follow-up turns via `conversation_id`.
- **Statistical, filtering, and grouped analysis**: Approved Python tools cover dataset summary, column info, row filtering (`eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `contains`, `in`, `not_in`, `is_null`, `not_null`), grouped or overall aggregation (`mean`, `sum`, `min`, `max`, `count`), and correlation analysis (`pearson`, `spearman`, `kendall`).
- **Interactive Plotly visualizations**: Generates `bar`, `line`, `histogram`, and `scatter` charts on the backend via Plotly Express, rendered interactively in the dashboard with zoom, pan, hover tooltips, fullscreen modal view, and PNG export (`plotly.js-dist-min`).
- **Multiple LLM providers & BYOK**:
  - **Local Ollama** (default: `http://localhost:11434`, model `qwen2.5:1.5b`, no API key required)
  - **OpenAI** (default base URL `https://api.openai.com/v1`, model `gpt-4o-mini`)
  - **Groq** (default base URL `https://api.groq.com/openai/v1`, model `llama-3.3-70b-versatile`)
  - **OpenRouter** (default base URL `https://openrouter.ai/api/v1`, model `meta-llama/llama-3.3-70b-instruct`)
  - **Custom API** (any OpenAI-compatible `/chat/completions` endpoint with custom base URL, model name, and optional Bearer API key)
- **Session-based provider configuration & security protections**: Server-issued 256-bit session tokens (`secrets.token_hex(32)`), in-memory per-session credential isolation guarded by `threading.RLock`, masked key display (`masked_key`), secret scrubbing on error messages, SSRF URL validation (HTTPS required for remote endpoints; loopback HTTP only when `ALLOW_LOCAL_CUSTOM_API=true`; private/link-local/reserved/multicast/cloud-metadata IPs blocked), disabled HTTP redirects, explicit connect/read timeouts, and sliding-window rate limiting on `/config/test`.

---

## Architecture

InsightForge uses a **single sequential manager loop** (not independent parallel agents). For each analysis request, `run_manager()` iteratively asks the configured LLM to pick one approved Python tool at a time (up to `MAX_TOOL_CALLS = 5`, with at most 1 retry nudge if no tool is called on an analytical or visualization request), executes the tool deterministically in Python, sanitizes raw Plotly figures out of the tool payload before returning evidence to the LLM, and then generates a unified response. When every executed tool is `aggregate_data`, summaries and key findings are produced deterministically in Python without an extra LLM explanation call.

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
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000` | `main.py` | Comma-separated allowed CORS origins |
| `DEFAULT_AI_PROVIDER` | `ollama` | `llm_client.py` | Default provider for unconfigured sessions |
| `ALLOW_LOCAL_CUSTOM_API` | `false` | `llm_client.py` | Set to `true` to permit loopback HTTP endpoints (required for local Ollama, vLLM, or LM Studio) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | `llm_client.py` | Default Ollama base URL |
| `DEFAULT_OLLAMA_MODEL` | `qwen2.5:1.5b` | `llm_client.py` | Default Ollama model |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | `llm_client.py` | Default OpenAI base URL |
| `DEFAULT_OPENAI_MODEL` | `gpt-4o-mini` | `llm_client.py` | Default OpenAI model |
| `INSIGHTFORGE_EXPORT_TTL` | `3600` | `export_store.py` | Lifetime (seconds) of temporary cleaned CSV exports |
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

All routes are defined in `backend/app/main.py`. Uploaded CSV files are read with `pd.read_csv(..., encoding="latin1")`. Session-aware endpoints accept the session token via the `X-Session-ID` header (preferred) and fall back to the request payload/form/query field where shown below.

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
| `POST /config/session` | None | `200`: `{"session_id": "<64-char hex token>"}` |
| `POST /config/test` | Header `X-Session-ID` (or `session_id` in JSON) + `ConfigPayload`. Does **not** save credentials. Rate-limited to `20/60s` per client IP and `10/60s` per session. | `200`: `{"success": true, "message": "..."}` <br> `400`: missing/invalid/expired token, URL validation failure, or provider connection error <br> `429`: rate limit exceeded |
| `POST /config/save` | Header `X-Session-ID` (or `session_id` in JSON) + `ConfigPayload` | `200`: `{"success": true, "config": {"session_id", "provider", "model", "base_url", "has_api_key", "masked_key"}}` <br> `400`: missing/invalid/expired token or invalid provider settings |
| `POST /config/clear` | Header `X-Session-ID` (or `session_id` in JSON `ConfigPayload`) | `200`: `{"success": true, "cleared": true \| false}` (removes credentials and invalidates the issued token) <br> `400`: missing/invalid/expired token |
| `GET /config/current` | Optional header `X-Session-ID` (or query param `session_id`). If omitted, returns default provider settings. | `200`: `{"session_id", "provider", "model", "base_url", "has_api_key", "masked_key"}` <br> `400`: invalid/expired token |

### Dataset Inspection & Cleaning

| Method & Path | Input | Response & Errors |
| --- | --- | --- |
| `POST /inspect` | `multipart/form-data`: `file` (required `.csv`) | `200`: JSON-safe report with `rows`, `columns`, `column_names`, `data_types`, `missing_values`, `missing_value_intelligence`, `duplicate_rows`, `statistics`, `numerical_analysis`, `categorical_analysis`, `correlation_analysis` <br> `400`: non-CSV file <br> `500`: processing error |
| `POST /clean` | `multipart/form-data`: `file` (required `.csv`), `threshold` (`float`, default `75.0`, must be `1`–`100`), `numerical_strategy` (`"median"` \| `"mean"`, default `"median"`), `categorical_fallback` (`str`, default `"Unknown"`), `remove_duplicates` (`bool`, default `true`), `outlier_treatment` (`"detect"` \| `"remove"` \| `"cap"`, default `"detect"`), `approved_drop_columns` (optional `str`, JSON list or comma-separated) | `200`: `original_rows`, `cleaned_rows`, `original_columns`, `cleaned_columns`, `columns`, `cleaning_report`, `download_id`, `download_url`, `download_filename` <br> `400`: invalid file, threshold, strategy, treatment, or column names <br> `500`: processing error |
| `GET /clean/download/{download_id}` | Path param `download_id` (16–64 chars `[a-zA-Z0-9_-]`) | `200`: `text/csv` file download (`FileResponse`) <br> `404`: invalid, missing, or expired export |

### AI Analysis

| Method & Path | Input | Response & Errors |
| --- | --- | --- |
| `POST /analyze` | `multipart/form-data`: `question` (required non-empty `str`), `file` (required `.csv` on first turn; forbidden on follow-ups), `conversation_id` (optional `str` for follow-ups), optional `session_id` form field or `X-Session-ID` header. If a supplied session token is invalid/unissued/expired, `/analyze` falls back to default local Ollama configuration instead of exposing any saved session credentials. | `200`: `question`, `selected_tool`, `arguments`, `summary`, `key_findings`, `results` (populated only for single-tool calls; otherwise `null`), `tool_results` (includes Plotly figure JSON for `visualize_data`), `tool_calls_count`, `stop_reason`, `conversation_history`, `conversation_id` <br> `400`: empty question, missing/invalid CSV, empty CSV, uploading a file with an existing `conversation_id`, or analysis `ValueError` <br> `404`: unknown `conversation_id` <br> `503`: LLM provider `RuntimeError` <br> `500`: unexpected error |

---

## Testing

### Backend tests (`pytest`)

Requires `backend/requirements-dev.txt`. Run from the repository root (`pytest.ini` sets `testpaths = backend/tests` and `pythonpath = backend`):

```bash
backend/venv/bin/pytest -q
```

Verified result in a clean virtual environment (**without** a live local Ollama server running): **269 passed, 1 skipped, 1 warning** (`StarletteDeprecationWarning` about `httpx`/`httpx2`) in 6.71s. Normal `pytest` runs mock Ollama HTTP requests and do not require Ollama to be installed or running.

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
- `npm --prefix frontend test`: **23 passed, 0 failed** (`node --test src/api/client.test.js`)
- `npm --prefix frontend run lint`: **passed** (0 errors, 0 warnings)
- `npm --prefix frontend run build`: **passed** (emits a Vite chunk-size warning because `plotly.js-dist-min` is bundled into the main JS chunk)

---

## Security and Limitations

This repository is intended for local use and portfolio/code review. It is **not** hardened as a multi-tenant production SaaS service. Current protections and known limitations:

- **Session-based provider configuration**: `POST /config/session` issues 256-bit random tokens stored in memory (`_ISSUED_SESSIONS`, `_USER_SESSIONS`) with a 1-hour (`3600s`) inactivity TTL. Saving, testing, reading, and clearing `/config/*` require a valid server-issued token. Note that `POST /config/session` itself is anonymous and has no built-in rate limiting or authentication; public deployments should place IP rate limiting or an API gateway in front of it.
- **No browser/disk persistence for API keys**: The frontend never writes API keys to `localStorage`, `sessionStorage`, or cookies, and clears the raw input after saving. The backend holds keys only in process memory, scrubs secrets/headers from error messages, and returns only `masked_key` (`••••••••<last4>`).
- **HTTPS & local endpoint policy**: Remote provider URLs must use `https://`. Plain `http://` loopback endpoints (`localhost`, `127.0.0.1`, `::1`) are rejected unless `ALLOW_LOCAL_CUSTOM_API=true` is explicitly set. Production deployments must enforce HTTPS/TLS at a reverse proxy and restrict `CORS_ORIGINS` to trusted origins.
- **Redirects & SSRF validation**: Outbound provider requests disable redirects (`allow_redirects=False`), reject 3xx responses, set explicit connect/read timeouts, and block private, loopback (when disallowed), link-local, multicast, reserved, unspecified, and known cloud-metadata IPv4/IPv6 addresses (`169.254.169.254`, `fd00:ec2::254`, `metadata.google.internal`, etc.).
- **DNS rebinding limitation (TOCTOU)**: `validate_custom_api_url()` resolves and validates hostnames prior to calling `requests`. Because the HTTP transport does not pin the resolved IP address, a theoretical DNS rebinding window remains between validation and connection.
- **In-memory state & multi-worker deployments**: Session tokens, BYOK credentials, rate-limit counters (`_TEST_RATE_LIMITS`), and conversations (`CONVERSATIONS`) live in per-process Python dictionaries. Restarting the server clears them, and running multiple Uvicorn/Gunicorn workers breaks session sharing unless sticky sessions or an external store (e.g., Redis) are used.
- **Conversation store gaps**: `backend/app/conversation_store.py` currently has no TTL/eviction limit and does not tie `conversation_id` to a session token.
- **Temporary cleaned CSV exports**: Cleaned files are written to local disk under `INSIGHTFORGE_EXPORT_DIR` (default: `<tempdir>/insightforge_clean_exports`) with a default TTL of `3600` seconds. Expiration cleanup runs lazily during `save_cleaned_export()` and `get_cleaned_export()` rather than on a background scheduler.
- **CSV encoding**: Backend endpoints decode uploaded CSV files with `encoding="latin1"`; UTF-8 files containing characters outside Latin-1 may display mojibake.

---

## Roadmap

The items below are **planned future improvements** (not yet implemented):

- Persistent/shared session, rate-limit, and conversation storage (e.g., Redis) with TTL eviction and conversation ownership checks.
- Code-splitting the frontend bundle to reduce the `plotly.js-dist-min` chunk size warning.
- Automated UTF-8 / encoding detection for CSV uploads and background cleanup for expired exports.
- Deployment configuration (e.g., containerization, reverse-proxy HTTPS setup, and CI workflow).

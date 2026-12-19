# Streamlit Cloud Deployment Plan — ArchGraph (in-process backend)

**Branch:** `streamlit-cloud-deploy` (created from `main`, not yet merged)  
**Target:** Streamlit Cloud (`streamlit.io`) — single-process app: `streamlit run frontend/app.py`  
**Key decision:** Dual-backend mode via `ARCHGRAPH_BACKEND_MODE`:
- `remote`: separately deployed FastAPI backend; Streamlit calls it over HTTP (current decoupled behavior).
- `local`: Streamlit imports backend modules directly and calls them in-process — no `uvicorn` subprocess, no HTTP `localhost:8000`, no second process. This is the Streamlit Cloud mode.

---

## Core constraint

Streamlit Cloud runs **one process per app**: `streamlit run <main file>`. It cannot expose a separately hosted FastAPI service inside the same app deployment.

ArchGraph is currently decoupled: Streamlit frontend (`frontend/app.py`) → HTTP → FastAPI backend (`api/main:app` on :8000). The frontend's `APIClient` defaults to `http://127.0.0.1:8000` (`frontend/utils/api_client.py:20`).

**Deployment approach:** run in `local` mode — `frontend/app.py` imports backend modules directly and calls them in-process. The backend (`api/main.py`, `core/*`, `services/*`) is pure Python + async — not coupled to an HTTP server — so no second process, no port, no CORS.

---

## Changes on branch `streamlit-cloud-deploy`

### 1. `frontend/utils/api_client.py` — swap HTTP internals for in-process calls

Keep the `APIClient` class and method names so `frontend/components/*` need no changes. Replace each HTTP request body with a direct backend-module call:

- `is_backend_alive` → `True` in in-process mode (engines are importable).
- GitHub tree → `GitHubService.parse_github_url(url)` (`services/github_service.py:79`) + `GitHubService.fetch_repo_tree(...)` (async via `asyncio.run`).
- Ingest GitHub / files → `asyncio.run(_ingest_github_logic(...))` / `asyncio.run(_ingest_files_logic(files))` (`api/main.py:310`, `:411`), which create a session, add files to `GraphifyEngine` + `LlamaIndexEngine`, build pipelines, and save artifacts via `storage`. Return the `IngestResponse` dict (job-shaped `status`/`result` preserved so polling callers keep working).
- Graph data / html / report → `storage.get_artifacts(session_id)` (`services/storage.py:191`) directly.
- Chat → per `session_id`, hold `GraphifyEngine` + `LlamaIndexEngine` + `CodebaseAgent` in `st.session_state` (mirrors `SESSIONS` dict in `api/main.py`); call `agent.stream_reasoning(messages, model_name, api_key, provider, session_id)` (`core/agent.py:287`), an async generator of SSE frames rendered by the UI.

### 2. `frontend/app.py` — backend mode switch

Read `os.getenv("ARCHGRAPH_BACKEND_MODE", "local")`:
- `local`: use the in-process adapter (Streamlit Cloud). Default.
- `remote`: keep existing `APIClient` → `http://127.0.0.1:8000` (local dev via `start.sh`, HF Spaces). Unchanged behaviour.

No uvicorn subprocess, no port 8000, no health-polling loop in the cloud (`local`) path.

### 3. `packages.txt` — optional build-speed trim

Currently `libreoffice` + `default-jdk`. markitdown handles docx/pptx/xlsx/pdf mostly via pure-Python libs. Verify imports still pass, then replace with `git build-essential curl` or remove. Optional, not blocking.

### 4. Secrets (Streamlit Cloud UI → Settings → Secrets) — not committed

`.env` stays gitignored. Streamlit injects secrets as env vars, read by `os.getenv(...)` in backend modules unchanged:
- `NVIDIA_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` — LLM chat + model validation
- `GITHUB_TOKEN` — optional, private repos / higher GitHub rate limits
- `ARCHGRAPH_BACKEND_MODE=local` — selects the in-process path on cloud

### 5. No changes (intentionally untouched)

- `api/main.py`, `core/*`, `services/*` — imported directly, not run as a server.
- `frontend/components/*`, `frontend/styles/*` — call `api_client.*` unchanged.
- `Dockerfile`, `docker-compose.yml`, `start.sh`, `requirements.txt` — kept for local/HF Spaces; Streamlit Cloud ignores them (uses `requirements.txt` + `frontend/app.py`).
- `.streamlit/config.toml` — already `headless = true`, CORS/XSRF off; compatible.

### What `start.sh` / local does after this branch

Unchanged: `start.sh` still launches uvicorn on :8000 + Streamlit on :7860 in HTTP mode (default `ARCHGRAPH_BACKEND_MODE=http`). Only Streamlit Cloud flips to in-process via the secret. No conflict because cloud never runs `start.sh`.

---

## Verification gates (in order)

1. **Baseline tests:** `pytest` green on `streamlit-cloud-deploy` before changes (already verified: **9 passed**).
2. **Local in-process smoke test:** `ARCHGRAPH_BACKEND_MODE=inprocess streamlit run frontend/app.py`; run GitHub tree → ingest → chat end-to-end with no :8000 backend running; confirm "SSE Live" and graph render.
3. **Streamlit Cloud deploy:** connect repo → branch `streamlit-cloud-deploy` → main file `frontend/app.py` → add secrets incl. `ARCHGRAPH_BACKEND_MODE=inprocess` → deploy → repeat smoke test on cloud URL.
4. **Merge:** `streamlit-cloud-deploy` → `main` via PR only after 1–3 pass.

---

## Risks / open items

- **Single-process memory (free tier ~1GB):** Streamlit + Graphify + shared FastEmbed ONNX (`BAAI/bge-small-en-v1.5`, `@lru_cache` shared across sessions) in one container. Mitigate via `MAX_ACTIVE_SESSIONS`/`MAX_INGESTION_JOBS`/`MAX_VECTOR_DOCUMENTS=800` and the existing 1-hour session purge.
- **Async in sync Streamlit:** drive async ingestion/chat with `asyncio.run()`; avoid creating a second event loop while one is open.
- **`api/main.py` import side effects:** importing it builds the FastAPI `app` object and sets the Windows Proactor policy, but starts no server — harmless inside Streamlit.
- **Long ingestion jobs:** may be interrupted by Streamlit Cloud session/idle timeouts on free tier; document as best-effort there.

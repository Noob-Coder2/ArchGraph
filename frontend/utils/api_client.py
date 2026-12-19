"""
Frontend API Client Adapter — dual backend mode.

MODES (env ``ARCHGRAPH_BACKEND_MODE``, default ``local``):
- ``local``  — Streamlit imports backend modules directly and calls them in-process.
               No ``uvicorn`` subprocess, no HTTP port, no second process. Streamlit Cloud mode.
- ``remote`` — Separately deployed FastAPI backend; Streamlit calls it over HTTP
               (the original decoupled behavior, used by local dev via ``start.sh``).

The public method names are unchanged so ``frontend/components/*`` need no edits.
"""

import asyncio
import base64
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Iterator, List, Optional, Tuple

import requests

from services.github_service import GitHubService
from services.storage import storage

# Backend orchestration modules — pure Python, importable without starting a server.
from api.main import SESSIONS, _ingest_files_logic, _ingest_github_logic, create_fresh_session
from api.models import IngestFilePayload
from core.agent import CodebaseAgent

BINARY_DOC_EXTS = {".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls"}

DEFAULT_POLL_INTERVAL = 2.0
DEFAULT_POLL_TIMEOUT = 600.0


# ---------------------------------------------------------------------------
# Async-generator -> synchronous generator adapter
# Streamlit's main thread is sync; backend chat is async. Each ``asyncio.run()``
# creates/frees its own event loop, so there is no conflict with Streamlit
# (which runs no loop on its main thread).
# ---------------------------------------------------------------------------

def _async_gen_to_sync(agen: AsyncGenerator[str, None]) -> Iterator[str]:
    """Yield items from an async generator in a synchronous context.

    Runs the async generator on a background thread with its own event loop and
    marshals items across a queue so callers can iterate synchronously.
    """
    q: "queue.Queue[Any]" = queue.Queue()
    sentinel = object()

    async def _consume() -> None:
        async for item in agen:
            q.put(item)

    def _runner() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(_consume())
        except BaseException as exc:  # noqa: BLE001 — surface to caller
            q.put(exc)
        finally:
            q.put(sentinel)
            try:
                loop.close()
            except Exception:
                pass

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        if isinstance(item, BaseException):
            raise item
        yield item


# ---------------------------------------------------------------------------
# Shared model validation (pure provider call, no HTTP)
# ---------------------------------------------------------------------------

def _validate_model(provider: str, model_name: str, api_key: Optional[str] = None) -> Tuple[bool, str]:
    provider = provider.lower().strip()
    api_key = (api_key or "").strip()
    if not model_name.strip():
        return False, "Model name cannot be empty."
    if not api_key:
        return False, f"No API key configured for {provider}."
    try:
        if "openai" in provider:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model=model_name, api_key=api_key, timeout=15, max_retries=0)
        elif "groq" in provider:
            from langchain_groq import ChatGroq

            llm = ChatGroq(model=model_name, api_key=api_key, timeout=15, max_retries=0)
        elif "nvidia" in provider:
            from langchain_nvidia_ai_endpoints import ChatNVIDIA

            llm = ChatNVIDIA(model=model_name, api_key=api_key, timeout=15, max_retries=0)
        elif "anthropic" in provider or "claude" in provider:
            from langchain_anthropic import ChatAnthropic

            llm = ChatAnthropic(model=model_name, api_key=api_key, timeout=15, max_retries=0)
        else:
            return False, f"Unsupported provider: {provider}"
        response = llm.invoke("Reply with OK.")
        if response:
            return True, f"{model_name} is working with {provider}."
        return False, f"Model {model_name} returned an empty response."
    except Exception as exc:
        return False, f"Model validation failed: {str(exc)}"


# ---------------------------------------------------------------------------
# Remote (HTTP) backend — original behaviour, preserved verbatim
# ---------------------------------------------------------------------------

class _HttpBackend:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def is_backend_alive(self) -> bool:
        try:
            res = requests.get(f"{self.base_url}/health", timeout=2.0)
            return res.status_code == 200 and res.json().get("status") == "ok"
        except Exception:
            return False

    def fetch_github_tree_backend(
        self, repo_url: str, branch: str = "main", token: Optional[str] = None
    ) -> Dict[str, Any]:
        """Requests repository file tree via FastAPI backend."""
        url = f"{self.base_url}/api/github/tree"
        payload = {"repo_url": repo_url, "branch": branch, "token": token}
        try:
            res = requests.post(url, json=payload, timeout=(10, 45))
            if res.status_code == 200:
                return res.json()
            try:
                detail = res.json().get("detail", res.text)
            except Exception:
                detail = res.text
            return {"status": "error", "detail": detail}
        except Exception as exc:
            return {"status": "error", "detail": str(exc)}

    def check_job_status(self, job_id: str) -> Dict[str, Any]:
        """Single non-blocking check of /api/ingest/jobs/{job_id}."""
        try:
            poll = requests.get(f"{self.base_url}/api/ingest/jobs/{job_id}", timeout=(10, 10))
            if poll.status_code == 200:
                return poll.json()
        except Exception:
            pass
        return {"status": "error", "detail": "Could not reach backend", "job_id": job_id}

    def _poll_job(
        self, job_id: str, poll_interval: float = DEFAULT_POLL_INTERVAL, timeout: float = DEFAULT_POLL_TIMEOUT
    ) -> Dict[str, Any]:
        """Poll /api/ingest/jobs/{job_id} until the job reaches a terminal state."""
        poll_url = f"{self.base_url}/api/ingest/jobs/{job_id}"
        deadline = time.time() + timeout
        last_data: Dict[str, Any] = {}
        while time.time() < deadline:
            try:
                poll = requests.get(poll_url, timeout=(10, 30))
                if poll.status_code == 200:
                    last_data = poll.json()
                    status = last_data.get("status")
                    if status == "completed":
                        return last_data.get("result") or {"status": "completed", "job_id": job_id}
                    if status == "failed":
                        return {
                            "status": "error",
                            "detail": last_data.get("error", "Ingestion job failed"),
                            "job_id": job_id,
                        }
            except Exception:
                pass
            time.sleep(poll_interval)
        return {
            "status": "error",
            "detail": f"Ingestion job {job_id} did not complete within {timeout}s",
            "job_id": job_id,
            "last": last_data,
        }

    def ingest_github_backend(
        self,
        repo_url: str,
        branch: str = "main",
        token: Optional[str] = None,
        selected_paths: Optional[List[str]] = None,
        max_files: int = 1000,
    ) -> Dict[str, Any]:
        """Triggers GitHub tarball ingestion and returns job_id immediately (non-blocking).
        Caller should poll check_job_status() until terminal state.
        """
        url = f"{self.base_url}/api/ingest/github"
        payload = {
            "repo_url": repo_url,
            "branch": branch,
            "token": token,
            "selected_paths": selected_paths,
            "max_files": max_files,
        }
        try:
            res = requests.post(url, json=payload, timeout=(10, 30))
            if res.status_code != 200:
                try:
                    detail = res.json().get("detail", res.text)
                except Exception:
                    detail = res.text
                return {"status": "error", "detail": detail}
            job = res.json()
            job_id = job.get("job_id")
            if not job_id:
                return {"status": "error", "detail": "Backend did not return a job_id."}
        except Exception as exc:
            return {"status": "error", "detail": str(exc)}
        return {"status": "queued", "job_id": job_id}

    def ingest_files_backend(self, files: List[Any]) -> Optional[Dict[str, Any]]:
        """
        Sends uploaded files to FastAPI backend.
        Binary rich documents (.pdf, .docx, .pptx, .xlsx) are Base64-encoded so
        MarkItDown conversion happens strictly on the backend.
        Returns immediately with job_id (non-blocking).
        """
        url = f"{self.base_url}/api/ingest/files"
        payload = {"files": []}
        for f in files:
            name = getattr(f, "name", "file.txt")
            ext = Path(name).suffix.lower()
            if hasattr(f, "seek"):
                f.seek(0)
            raw = f.read()
            if isinstance(raw, str):
                raw_bytes = raw.encode("utf-8", errors="replace")
            else:
                raw_bytes = raw
            if ext in BINARY_DOC_EXTS:
                b64_str = base64.b64encode(raw_bytes).decode("ascii")
                payload["files"].append({"filename": name, "content": "", "content_base64": b64_str})
            else:
                text_str = raw_bytes.decode("utf-8", errors="replace")
                payload["files"].append({"filename": name, "content": text_str, "content_base64": None})
        try:
            res = requests.post(url, json=payload, timeout=(10, 30))
            if res.status_code != 200:
                return None
            job = res.json()
            job_id = job.get("job_id")
            if not job_id:
                return None
        except Exception:
            return None
        return {"status": "queued", "job_id": job_id}

    def get_graph_data_backend(self, session_id: str) -> Optional[Dict[str, Any]]:
        try:
            res = requests.get(f"{self.base_url}/api/graph/{session_id}", timeout=(10, 60))
            if res.status_code == 200:
                return res.json()
            return None
        except Exception:
            return None

    def get_graph_html_backend(self, session_id: str) -> Optional[str]:
        try:
            res_html = requests.get(f"{self.base_url}/api/graph/{session_id}/html", timeout=(10, 60))
            if res_html.status_code == 200:
                return res_html.text
            return None
        except Exception:
            return None

    def get_graph_report_backend(self, session_id: str) -> Optional[str]:
        try:
            res = requests.get(f"{self.base_url}/api/graph/{session_id}/report", timeout=(10, 60))
            if res.status_code == 200:
                return res.json().get("report", "")
            return None
        except Exception:
            return None

    def validate_model(
        self, provider: str, model_name: str, api_key: Optional[str] = None
    ) -> Tuple[bool, str]:
        return _validate_model(provider, model_name, api_key)


# ---------------------------------------------------------------------------
# Local (in-process) backend — calls backend modules directly
# ---------------------------------------------------------------------------

class _LocalBackend:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def is_backend_alive(self) -> bool:
        return True

    def fetch_github_tree_backend(
        self, repo_url: str, branch: str = "main", token: Optional[str] = None
    ) -> Dict[str, Any]:
        parsed = GitHubService.parse_github_url(repo_url)
        if not parsed:
            return {"status": "error", "detail": "Invalid GitHub URL format."}
        try:
            tree, warning = asyncio.run(
                GitHubService.fetch_repo_tree(
                    parsed["owner"], parsed["repo"], branch, token=token
                )
            )
        except Exception as exc:
            return {"status": "error", "detail": str(exc)}
        if tree is None:
            return {"status": "error", "detail": warning or "Could not fetch repository tree from GitHub."}
        structured = GitHubService.build_tree_structure(tree)
        tree_nodes = GitHubService.get_tree_select_nodes(structured)
        return {
            "owner": parsed["owner"],
            "repo": parsed["repo"],
            "branch": branch,
            "file_count": len(tree),
            "tree_nodes": tree_nodes,
            "warning": warning,
        }

    def _store_job(
        self,
        job_id: str,
        status: str,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        self._jobs[job_id] = {"status": status, "result": result, "error": error, "job_id": job_id}

    def ingest_github_backend(
        self,
        repo_url: str,
        branch: str = "main",
        token: Optional[str] = None,
        selected_paths: Optional[List[str]] = None,
        max_files: int = 1000,
    ) -> Dict[str, Any]:
        parsed = GitHubService.parse_github_url(repo_url)
        if not parsed:
            return {"status": "error", "detail": "Invalid GitHub URL format."}
        import uuid

        job_id = "ghjob:" + uuid.uuid4().hex[:12]
        try:
            result = asyncio.run(
                _ingest_github_logic(
                    owner=parsed["owner"],
                    repo=parsed["repo"],
                    branch=branch,
                    token=token,
                    selected_paths=selected_paths,
                    max_files=max_files,
                )
            )
            self._store_job(job_id, "completed", result=result.model_dump())
        except Exception as exc:
            self._store_job(job_id, "failed", error=str(exc))
            return {"status": "error", "detail": str(exc), "job_id": job_id}
        return {"status": "queued", "job_id": job_id}

    def ingest_files_backend(self, files: List[Any]) -> Optional[Dict[str, Any]]:
        payload_files: List[IngestFilePayload] = []
        for f in files:
            name = getattr(f, "name", "file.txt")
            ext = Path(name).suffix.lower()
            if hasattr(f, "seek"):
                f.seek(0)
            raw = f.read()
            if isinstance(raw, str):
                raw_bytes = raw.encode("utf-8", errors="replace")
            else:
                raw_bytes = raw
            if ext in BINARY_DOC_EXTS:
                b64_str = base64.b64encode(raw_bytes).decode("ascii")
                payload_files.append(IngestFilePayload(filename=name, content="", content_base64=b64_str))
            else:
                text_str = raw_bytes.decode("utf-8", errors="replace")
                payload_files.append(IngestFilePayload(filename=name, content=text_str, content_base64=None))
        import uuid

        job_id = "filejob:" + uuid.uuid4().hex[:12]
        try:
            result = asyncio.run(_ingest_files_logic(files=payload_files))
            self._store_job(job_id, "completed", result=result.model_dump())
        except Exception as exc:
            self._store_job(job_id, "failed", error=str(exc))
            return {"status": "error", "detail": str(exc), "job_id": job_id}
        return {"status": "queued", "job_id": job_id}

    def check_job_status(self, job_id: str) -> Dict[str, Any]:
        job = self._jobs.get(job_id)
        if not job:
            return {"status": "error", "detail": "Job not found.", "job_id": job_id}
        return job

    def _poll_job(
        self, job_id: str, poll_interval: float = DEFAULT_POLL_INTERVAL, timeout: float = DEFAULT_POLL_TIMEOUT
    ) -> Dict[str, Any]:
        # Local ingestion runs synchronously inside ingest_*_backend, so the
        # first poll already sees a terminal state. Loop kept for interface parity.
        deadline = time.time() + timeout
        while time.time() < deadline:
            res = self.check_job_status(job_id)
            status = res.get("status")
            if status == "completed":
                return res.get("result") or {"status": "completed", "job_id": job_id}
            if status == "failed":
                return {
                    "status": "error",
                    "detail": res.get("error", "Ingestion job failed"),
                    "job_id": job_id,
                }
            if status == "error":
                return res
            time.sleep(poll_interval)
        return {
            "status": "error",
            "detail": f"Ingestion job {job_id} did not complete within {timeout}s",
            "job_id": job_id,
        }

    def get_graph_data_backend(self, session_id: str) -> Optional[Dict[str, Any]]:
        artifacts = storage.get_artifacts(session_id)
        if artifacts and artifacts.get("graph_json"):
            import json

            raw = json.loads(artifacts["graph_json"])
            nodes = [
                {
                    "id": str(n.get("id", "")),
                    "label": str(n.get("label", "")),
                    "type": str(n.get("file_type", n.get("type", "symbol"))),
                    "filepath": str(n.get("source_file", n.get("filepath", ""))),
                }
                for n in raw.get("nodes", [])
            ]
            edges = [
                {
                    "source": str(e.get("source", "")),
                    "target": str(e.get("target", "")),
                    "relation": str(e.get("relation", "relates")),
                }
                for e in raw.get("links", raw.get("edges", []))
            ]
            return {"session_id": session_id, "nodes": nodes, "edges": edges}
        return None

    def get_graph_html_backend(self, session_id: str) -> Optional[str]:
        artifacts = storage.get_artifacts(session_id)
        if artifacts and artifacts.get("graph_html"):
            return artifacts["graph_html"]
        return None

    def get_graph_report_backend(self, session_id: str) -> Optional[str]:
        artifacts = storage.get_artifacts(session_id)
        if artifacts and artifacts.get("graph_report_md"):
            return artifacts["graph_report_md"]
        return None

    def _get_or_create_container(self, session_id: str) -> Any:
        container = SESSIONS.get(session_id)
        if container is None:
            container = asyncio.run(create_fresh_session())
        return container

    def stream_chat_reasoning(
        self,
        session_id: str,
        messages: List[Dict[str, str]],
        model: str,
        api_key: str,
        provider: str = "nvidia",
        is_first_call: bool = False,
    ) -> Iterator[str]:
        """Yield raw SSE-frame lines from the in-process CodebaseAgent."""
        container = self._get_or_create_container(session_id)
        agent: CodebaseAgent = container.agent
        agen: AsyncGenerator[str, None] = agent.stream_reasoning(
            messages=messages,
            model_name=model,
            api_key=api_key,
            provider=provider,
            session_id=session_id,
            is_first_call=is_first_call,
        )
        for frame in _async_gen_to_sync(agen):
            for line in frame.splitlines():
                yield line

    def validate_model(
        self, provider: str, model_name: str, api_key: Optional[str] = None
    ) -> Tuple[bool, str]:
        return _validate_model(provider, model_name, api_key)


# ---------------------------------------------------------------------------
# Public facade — method names unchanged so components need no edits
# ---------------------------------------------------------------------------

class APIClient:
    """Pure adapter connecting the Streamlit UI to the backend.

    Dispatches to an in-process backend (``local`` mode) or an HTTP backend
    (``remote`` mode) based on ``ARCHGRAPH_BACKEND_MODE``.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.mode = os.getenv("ARCHGRAPH_BACKEND_MODE", "local").lower()
        self.base_url = base_url.rstrip("/")
        if self.mode == "remote":
            self._backend = _HttpBackend(self.base_url)
        else:
            self._backend = _LocalBackend()

    # --- capability ---
    def is_backend_alive(self) -> bool:
        return self._backend.is_backend_alive()

    # --- github tree ---
    def fetch_github_tree_backend(
        self, repo_url: str, branch: str = "main", token: Optional[str] = None
    ) -> Dict[str, Any]:
        return self._backend.fetch_github_tree_backend(repo_url, branch, token)

    # --- job polling (used by ingestion dock) ---
    def check_job_status(self, job_id: str) -> Dict[str, Any]:
        return self._backend.check_job_status(job_id)

    def _poll_job(
        self, job_id: str, poll_interval: float = DEFAULT_POLL_INTERVAL, timeout: float = DEFAULT_POLL_TIMEOUT
    ) -> Dict[str, Any]:
        return self._backend._poll_job(job_id, poll_interval, timeout)

    # --- ingestion ---
    def ingest_github_backend(
        self,
        repo_url: str,
        branch: str = "main",
        token: Optional[str] = None,
        selected_paths: Optional[List[str]] = None,
        max_files: int = 1000,
    ) -> Dict[str, Any]:
        return self._backend.ingest_github_backend(
            repo_url=repo_url,
            branch=branch,
            token=token,
            selected_paths=selected_paths,
            max_files=max_files,
        )

    def ingest_files_backend(self, files: List[Any]) -> Optional[Dict[str, Any]]:
        return self._backend.ingest_files_backend(files)

    # --- graph artifacts ---
    def get_graph_data_backend(self, session_id: str) -> Optional[Dict[str, Any]]:
        return self._backend.get_graph_data_backend(session_id)

    def get_graph_html_backend(self, session_id: str) -> Optional[str]:
        return self._backend.get_graph_html_backend(session_id)

    def get_graph_report_backend(self, session_id: str) -> Optional[str]:
        return self._backend.get_graph_report_backend(session_id)

    # --- chat ---
    def stream_chat_reasoning(
        self,
        session_id: str,
        messages: List[Dict[str, str]],
        model: str,
        api_key: str,
        provider: str = "nvidia",
        is_first_call: bool = False,
    ) -> Iterator[str]:
        return self._backend.stream_chat_reasoning(
            session_id=session_id,
            messages=messages,
            model=model,
            api_key=api_key,
            provider=provider,
            is_first_call=is_first_call,
        )

    # --- model validation ---
    def validate_model(
        self, provider: str, model_name: str, api_key: Optional[str] = None
    ) -> Tuple[bool, str]:
        return self._backend.validate_model(provider, model_name, api_key)
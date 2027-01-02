"""Zero-dependency Localhost Web Studio HTTP + SSE Server (`fh2 ui` / `fh2 --ui`).

Provides a native-app-like browser GUI on `http://127.0.0.1:7860` using Python's stdlib
`ThreadingHTTPServer` and Server-Sent Events (SSE) — requiring zero Electron packaging or
macOS Gatekeeper developer-signing fees.

Security:
  - Bound to `127.0.0.1` by default.
  - Validates `Host` header against loopback/bound host (prevents DNS rebinding).
  - Validates `Origin` header on all `POST` requests (prevents cross-origin localhost CSRF).
  - Never returns raw API keys in any API response (`StudioConfig.to_public_dict()`).
"""

from __future__ import annotations

import json
import mimetypes
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from harness2.core import tree as harness_tree

from .. import PACKAGE_ROOT, __version__
from ..benchmark_summary import load_benchmark_overview
from ..cli import collect_doctor_report
from ..config import StudioConfig
from ..freehand_orchestrator import (
    CarbonBridgeFreeHandBackend,
    FreeHandOrchestrator,
    OpenAICompatibleFreeHandBackend,
    SoloFreeHandBackend,
)
from ..graph import GraphRunner
from ..quorum import QuorumStore
from ..qwen_worker import ChatBackend, OpenAICompatibleQwenBackend, QwenCodingWorker
from ..surface import QWEN_CODING_SURFACE
from ..system_one import SystemOneEngine
from ..tunnel import _open_url, probe_tunnel

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


@dataclass
class RunRecord:
    run_id: str
    task: str
    workdir: str
    verify_cmd: str
    provider: str
    engine: str
    difficulty: str
    category: str
    max_turns: int
    enable_witness: bool = False
    status: str = "running"  # running | succeeded | failed | cancelled
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    session_id: str = ""
    meter: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    cond: threading.Condition = field(default_factory=threading.Condition)
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def append_event(self, ev: dict[str, Any]) -> None:
        with self.cond:
            idx = len(self.events)
            enriched = {"seq": idx, **ev}
            if isinstance(ev.get("meter"), dict):
                self.meter = dict(ev["meter"])
            if ev.get("session_id"):
                self.session_id = str(ev["session_id"])
            self.events.append(enriched)
            self.cond.notify_all()

    def mark_finished(self, *, status: str, result: dict[str, Any] | None = None, error: str = "") -> None:
        with self.cond:
            self.status = status
            self.finished_at = time.time()
            if result is not None:
                self.result = result
                if isinstance(result.get("meter"), dict):
                    self.meter = dict(result["meter"])
            if error:
                self.error = error
            self.cond.notify_all()

    def to_summary(self) -> dict[str, Any]:
        with self.cond:
            return {
                "run_id": self.run_id,
                "session_id": self.session_id,
                "task": self.task,
                "workdir": self.workdir,
                "verify_cmd": self.verify_cmd,
                "provider": self.provider,
                "engine": self.engine,
                "difficulty": self.difficulty,
                "category": self.category,
                "max_turns": self.max_turns,
                "status": self.status,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 1),
                "meter": self.meter,
                "event_count": len(self.events),
                "error": self.error,
                "summary": (self.result or {}).get("summary", ""),
            }

    def to_detail(self) -> dict[str, Any]:
        base = self.to_summary()
        with self.cond:
            base["result"] = self.result
        return base


class StudioContext:
    """Shared state across HTTP handler threads for `fh2 ui`."""

    def __init__(
        self,
        state_dir: Path | str = Path(".fh2"),
        *,
        default_workdir: Path | None = None,
        bound_host: str = "127.0.0.1",
        worker_backend_factory: Callable[[StudioConfig], ChatBackend] | None = None,
        frontier_backend_factory: Callable[[StudioConfig, dict[str, str], Path], Any] | None = None,
    ):
        self.state_dir = Path(state_dir).resolve()
        self.quorum = QuorumStore(self.state_dir)
        self.bound_host = bound_host
        self.worker_backend_factory = worker_backend_factory
        self.frontier_backend_factory = frontier_backend_factory
        self._lock = threading.Lock()
        self._runs: dict[str, RunRecord] = {}
        self._run_order: list[str] = []

        if default_workdir is not None:
            cfg = StudioConfig.load(self.state_dir)
            if not (self.state_dir / "ui_config.json").is_file():
                cfg.default_workdir = str(default_workdir.resolve())
                cfg.save(self.state_dir)

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = list(reversed(self._run_order[-40:]))
            recs = [self._runs[rid] for rid in ids if rid in self._runs]
        return [r.to_summary() for r in recs]

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock:
            return self._runs.get(run_id)

    def start_run(self, payload: dict[str, Any]) -> RunRecord:
        task = str(payload.get("task") or "").strip()
        if not task:
            raise ValueError("Task description is required.")

        cfg = StudioConfig.load(self.state_dir)
        raw_wd = str(payload.get("workdir") or cfg.default_workdir or ".").strip()
        workdir = Path(raw_wd).expanduser().resolve()
        if bool(payload.get("create_workdir", False)):
            workdir.mkdir(parents=True, exist_ok=True)
        if not workdir.is_dir():
            raise ValueError(f"Workspace directory does not exist: {workdir}")

        if payload.get("provider"):
            cfg.frontier_provider = str(payload["provider"]).strip()
        if payload.get("frontier_model"):
            cfg.frontier_model = str(payload["frontier_model"]).strip()

        resolved = cfg.resolve_frontier()
        prov = resolved["provider"]
        engine = str(payload.get("engine") or "freehand-v5").strip().lower()
        if engine not in ("freehand-v5", "graph"):
            engine = "freehand-v5"

        if (
            engine == "freehand-v5"
            and prov not in ("solo", "carbon-bridge")
            and not resolved["api_key"]
            and self.frontier_backend_factory is None
        ):
            raise ValueError(
                f"Missing Frontier API key ({resolved['api_key_source']}). "
                "Add a key in Connections & Setup, or choose 'Solo Qwen4 ($0 Local Mode)'."
            )

        verify_cmd = str(payload.get("verify_cmd") or "").strip()
        difficulty = str(payload.get("difficulty") or "medium").strip().lower()
        if difficulty not in ("easy", "medium", "hard"):
            difficulty = "medium"
        category = str(payload.get("category") or "general").strip() or "general"
        max_turns = max(2, min(40, int(payload.get("max_turns") or cfg.max_orchestrator_turns or 12)))

        run_id = f"run-{uuid.uuid4().hex[:8]}"
        rec = RunRecord(
            run_id=run_id,
            task=task,
            workdir=str(workdir),
            verify_cmd=verify_cmd,
            provider=prov if engine == "freehand-v5" else "andorra-graph-v4",
            engine=engine,
            difficulty=difficulty,
            category=category,
            max_turns=max_turns,
            enable_witness=bool(payload.get("enable_witness", False)),
        )
        with self._lock:
            self._runs[run_id] = rec
            self._run_order.append(run_id)

        t = threading.Thread(
            target=self._execute_run_thread,
            args=(rec, cfg, resolved),
            name=f"fh2-{run_id}",
            daemon=True,
        )
        t.start()
        return rec

    def _build_worker(self, cfg: StudioConfig) -> QwenCodingWorker:
        store = QuorumStore(self.state_dir)
        if self.worker_backend_factory is not None:
            w_backend = self.worker_backend_factory(cfg)
        else:
            w_backend = OpenAICompatibleQwenBackend(cfg.to_tunnel_config())
        return QwenCodingWorker(w_backend, store.active_harness_dir)

    def _execute_run_thread(
        self, rec: RunRecord, cfg: StudioConfig, resolved: dict[str, str]
    ) -> None:
        try:
            store = QuorumStore(self.state_dir)
            worker = self._build_worker(cfg)
            sys1 = SystemOneEngine.from_url(
                cfg.system1_url or None,
                mode=cfg.system1_mode,
                model=cfg.system1_model,
            )

            if rec.engine == "graph":
                rec.append_event(
                    {
                        "source": "graph",
                        "type": "session_start",
                        "task": rec.task,
                        "workdir": rec.workdir,
                        "provider": "andorra-graph-v4",
                        "ts": time.time(),
                    }
                )
                runner = GraphRunner(worker, sys1)
                gres = runner.run(
                    task=rec.task,
                    workdir=Path(rec.workdir),
                    graph="auto",
                    verify_cmd=rec.verify_cmd,
                    difficulty=rec.difficulty,
                    category=rec.category,
                )
                gdict = gres.to_dict()
                rec.append_event(
                    {
                        "source": "graph",
                        "type": "session_done",
                        "result": gdict,
                        "ts": time.time(),
                    }
                )
                status = "cancelled" if rec.cancel_event.is_set() else ("succeeded" if gres.ok else "failed")
                rec.mark_finished(status=status, result=gdict)
                return

            if self.frontier_backend_factory is not None:
                f_backend = self.frontier_backend_factory(cfg, resolved, self.state_dir)
            elif resolved["provider"] == "solo":
                f_backend = SoloFreeHandBackend()
            elif resolved["provider"] == "carbon-bridge":
                f_backend = CarbonBridgeFreeHandBackend(queue_dir=self.state_dir / "freehand_queue")
            else:
                f_backend = OpenAICompatibleFreeHandBackend(
                    resolved["api_base"],
                    model=resolved["model"],
                    api_key=resolved["api_key"],
                )

            orch = FreeHandOrchestrator(
                frontier_backend=f_backend,
                worker=worker,
                system_one=sys1,
                quorum_store=store,
                state_dir=self.state_dir,
                max_orchestrator_turns=rec.max_turns,
                event_cb=rec.append_event,
                cancel_event=rec.cancel_event,
                enable_witness=rec.enable_witness,
            )
            res = orch.run(
                task=rec.task,
                workdir=Path(rec.workdir),
                difficulty=rec.difficulty,
                category=rec.category,
                default_verify_cmd=rec.verify_cmd,
            )
            if rec.cancel_event.is_set():
                rec.mark_finished(status="cancelled", result=res.to_dict(), error="Cancelled by user")
            else:
                rec.mark_finished(
                    status="succeeded" if res.ok else "failed",
                    result=res.to_dict(),
                    error="" if res.ok else res.summary,
                )
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            rec.append_event(
                {
                    "source": "server",
                    "type": "run_error",
                    "error": err,
                    "ts": time.time(),
                }
            )
            status = "cancelled" if rec.cancel_event.is_set() else "failed"
            rec.mark_finished(status=status, error=err)


def compute_workspace_diff(workdir: Path) -> dict[str, Any]:
    if not workdir.is_dir():
        return {"ok": False, "error": f"Directory not found: {workdir}", "is_git": False, "diff": ""}

    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if inside.returncode == 0 and inside.stdout.strip() == "true":
            p_status = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=10,
                errors="replace",
            )
            p_stat = subprocess.run(
                ["git", "diff", "--stat"],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=10,
                errors="replace",
            )
            p_diff = subprocess.run(
                ["git", "diff"],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=15,
                errors="replace",
            )
            diff_txt = (p_diff.stdout or "")[:120_000]
            return {
                "ok": True,
                "is_git": True,
                "workdir": str(workdir),
                "status": (p_status.stdout or "").strip(),
                "stat": (p_stat.stdout or "").strip(),
                "diff": diff_txt,
            }
    except Exception:  # noqa: BLE001
        pass

    files = sorted(
        str(p.relative_to(workdir))
        for p in workdir.rglob("*")
        if p.is_file() and not any(part.startswith(".") or part == "__pycache__" for part in p.parts)
    )[:80]
    return {
        "ok": True,
        "is_git": False,
        "workdir": str(workdir),
        "status": "\n".join(f"  {f}" for f in files),
        "stat": f"{len(files)} workspace file(s) (not a Git repository)",
        "diff": "",
    }


def list_saved_sessions(state_dir: Path) -> list[dict[str, Any]]:
    sroot = state_dir / "freehand_sessions"
    if not sroot.is_dir():
        return []
    items: list[dict[str, Any]] = []
    dirs = sorted(
        (d for d in sroot.iterdir() if d.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:50]
    for d in dirs:
        res_file = d / "result.json"
        task_file = d / "task.md"
        task_txt = task_file.read_text(encoding="utf-8", errors="replace").strip()[:220] if task_file.is_file() else ""
        res_data: dict[str, Any] = {}
        if res_file.is_file():
            try:
                res_data = json.loads(res_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                res_data = {}
        items.append(
            {
                "session_id": d.name,
                "updated_at": d.stat().st_mtime,
                "ok": res_data.get("ok"),
                "summary": str(res_data.get("summary") or "")[:300],
                "task": task_txt,
                "meter": res_data.get("meter") or {},
                "chunks_count": len(res_data.get("chunks") or []),
                "final_diff_bytes": res_data.get("final_diff_bytes", 0),
            }
        )
    return items


def load_saved_session_detail(state_dir: Path, session_id: str) -> dict[str, Any] | None:
    safe_name = Path(session_id).name
    d = state_dir / "freehand_sessions" / safe_name
    if not d.is_dir():
        return None
    out: dict[str, Any] = {"session_id": safe_name}
    for fname, key in (("task.md", "task"), ("prompt.md", "prompt")):
        fp = d / fname
        out[key] = fp.read_text(encoding="utf-8", errors="replace") if fp.is_file() else ""
    for fname, key in (("result.json", "result"), ("transcript.json", "transcript")):
        fp = d / fname
        if fp.is_file():
            try:
                out[key] = json.loads(fp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                out[key] = None
        else:
            out[key] = None
    return out


class StudioHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler], ctx: StudioContext):
        super().__init__(server_address, handler_cls)
        self.ctx = ctx


class StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def ctx(self) -> StudioContext:
        return self.server.ctx  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep terminal quiet unless an actual server error occurs
        return

    def _allowed_hosts(self) -> set[str]:
        allowed = set(ALLOWED_LOOPBACK_HOSTS)
        if self.ctx.bound_host and self.ctx.bound_host != "0.0.0.0":
            allowed.add(self.ctx.bound_host.lower())
        return allowed

    def _check_host_and_origin(self, *, require_same_origin: bool) -> str | None:
        allowed = self._allowed_hosts()
        if self.ctx.bound_host != "0.0.0.0":
            raw_host = (self.headers.get("Host") or "").strip().lower()
            host_only = raw_host.split(":")[0] if not raw_host.startswith("[") else raw_host.split("]")[0] + "]"
            if host_only and host_only not in allowed:
                return f"Blocked invalid Host header: {raw_host}"

        if require_same_origin:
            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                parsed = urllib.parse.urlparse(origin)
                ohost = (parsed.hostname or "").lower()
                if ohost not in allowed and self.ctx.bound_host != "0.0.0.0":
                    return f"Blocked cross-origin POST from Origin: {origin}"
        return None

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > 2_000_000:
            raise ValueError("Request payload too large (>2 MB).")
        raw = self.rfile.read(length).decode("utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object body.")
        return parsed

    def _serve_static(self, rel_path: str) -> None:
        target = (STATIC_DIR / rel_path).resolve()
        if target != STATIC_DIR and STATIC_DIR not in target.parents:
            self._send_json({"ok": False, "error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
            return
        if not target.is_file():
            self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        sec_err = self._check_host_and_origin(require_same_origin=False)
        if sec_err:
            self._send_json({"ok": False, "error": sec_err}, status=HTTPStatus.FORBIDDEN)
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._serve_static("index.html")
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/") :])
            return

        if path == "/api/status":
            cfg = StudioConfig.load(self.ctx.state_dir)
            self._send_json(
                {
                    "ok": True,
                    "version": __version__,
                    "doctor": collect_doctor_report(self.ctx.state_dir, ping=False),
                    "config": cfg.to_public_dict(),
                    "runs": self.ctx.list_runs(),
                    "benchmarks": load_benchmark_overview(PACKAGE_ROOT),
                }
            )
            return

        if path == "/api/runs":
            self._send_json({"ok": True, "runs": self.ctx.list_runs()})
            return

        if path.startswith("/api/runs/"):
            parts = [p for p in path.split("/") if p]  # ["api", "runs", "<id>", ...]
            if len(parts) >= 3:
                rid = parts[2]
                rec = self.ctx.get_run(rid)
                if rec is None:
                    self._send_json({"ok": False, "error": f"Unknown run `{rid}`"}, status=HTTPStatus.NOT_FOUND)
                    return
                if len(parts) == 3:
                    self._send_json({"ok": True, "run": rec.to_detail()})
                    return
                if len(parts) == 4 and parts[3] == "diff":
                    self._send_json(compute_workspace_diff(Path(rec.workdir)))
                    return
                if len(parts) == 4 and parts[3] == "events":
                    since = max(0, int((qs.get("since") or ["0"])[0] or 0))
                    self._stream_run_sse(rec, since=since)
                    return

        if path == "/api/diff":
            cfg = StudioConfig.load(self.ctx.state_dir)
            wd_raw = (qs.get("workdir") or [cfg.default_workdir or "."])[0]
            self._send_json(compute_workspace_diff(Path(wd_raw).expanduser().resolve()))
            return

        if path == "/api/harness":
            store = QuorumStore(self.ctx.state_dir)
            tree = harness_tree.read_tree(QWEN_CODING_SURFACE, store.active_harness_dir)
            census = harness_tree.validate(QWEN_CODING_SURFACE, tree, allow_subagents=True)
            buckets = store.list_buckets()
            for b in buckets[:25]:
                b["votes"] = store.bucket_votes(b["bucket_key"])
            self._send_json(
                {
                    "ok": True,
                    "version": f"v{store.current_version()}",
                    "active_harness_dir": str(store.active_harness_dir),
                    "quorum_required": store.min_votes_exclusive + 1,
                    "census": census,
                    "files": tree,
                    "buckets": buckets,
                    "history": store.list_versions(),
                }
            )
            return

        if path == "/api/sessions":
            self._send_json({"ok": True, "sessions": list_saved_sessions(self.ctx.state_dir)})
            return

        if path.startswith("/api/sessions/"):
            sid = path[len("/api/sessions/") :].strip("/")
            detail = load_saved_session_detail(self.ctx.state_dir, sid)
            if detail is None:
                self._send_json({"ok": False, "error": "Session not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({"ok": True, "session": detail})
            return

        if path == "/api/benchmarks":
            self._send_json({"ok": True, "benchmarks": load_benchmark_overview(PACKAGE_ROOT)})
            return

        self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        sec_err = self._check_host_and_origin(require_same_origin=True)
        if sec_err:
            self._send_json({"ok": False, "error": sec_err}, status=HTTPStatus.FORBIDDEN)
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/config":
            cfg = StudioConfig.load(self.ctx.state_dir)
            for str_field in (
                "frontier_provider",
                "frontier_api_base",
                "frontier_model",
                "frontier_api_key_env",
                "qwen_api_base",
                "qwen_model",
                "qwen_reasoning_effort",
                "system1_url",
                "system1_model",
                "system1_mode",
                "default_workdir",
            ):
                if str_field in body and body[str_field] is not None:
                    setattr(cfg, str_field, str(body[str_field]).strip())
            if "max_orchestrator_turns" in body and body["max_orchestrator_turns"] is not None:
                cfg.max_orchestrator_turns = max(2, min(40, int(body["max_orchestrator_turns"])))
            if body.get("clear_frontier_api_key"):
                cfg.frontier_api_key = ""
            elif body.get("frontier_api_key"):
                cfg.frontier_api_key = str(body["frontier_api_key"]).strip()
            if body.get("clear_qwen_api_key"):
                cfg.qwen_api_key = "none"
            elif body.get("qwen_api_key"):
                cfg.qwen_api_key = str(body["qwen_api_key"]).strip()
            cfg.save(self.ctx.state_dir)
            self._send_json({"ok": True, "config": cfg.to_public_dict()})
            return

        if path == "/api/probe":
            self._send_json(self._handle_probe(body))
            return

        if path == "/api/runs":
            try:
                rec = self.ctx.start_run(body)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True, "run": rec.to_summary()}, status=HTTPStatus.CREATED)
            return

        if path.startswith("/api/runs/") and path.endswith("/cancel"):
            parts = [p for p in path.split("/") if p]
            if len(parts) == 4 and parts[3] == "cancel":
                rec = self.ctx.get_run(parts[2])
                if rec is None:
                    self._send_json({"ok": False, "error": "Run not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                rec.cancel_event.set()
                rec.append_event(
                    {
                        "source": "server",
                        "type": "cancel_requested",
                        "ts": time.time(),
                    }
                )
                self._send_json({"ok": True, "run": rec.to_summary()})
                return

        if path == "/api/vote":
            comp = str(body.get("component") or "").strip()
            feat = str(body.get("feature") or "").strip()
            prop = str(body.get("proposal") or "").strip()
            if not (comp and feat and prop):
                self._send_json(
                    {"ok": False, "error": "`component`, `feature`, and `proposal` are required."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            store = QuorumStore(self.ctx.state_dir)
            voter = str(body.get("voter_model") or "fh2-web-studio").strip()
            auto_evolve = bool(body.get("auto_evolve", True))
            offline_probe = bool(body.get("offline_probe", True))
            w_backend = None
            if not offline_probe:
                try:
                    cfg = StudioConfig.load(self.ctx.state_dir)
                    w_backend = OpenAICompatibleQwenBackend(cfg.to_tunnel_config(), timeout=45.0)
                except Exception:  # noqa: BLE001
                    w_backend = None
            try:
                outcome = store.cast_vote(
                    component=comp,
                    feature=feat,
                    proposal=prop,
                    chunk_id=str(body.get("chunk_id") or ""),
                    voter_model=voter,
                    worker_backend=w_backend,
                    auto_evolve=auto_evolve,
                )
                self._send_json({"ok": True, "outcome": outcome.to_dict()})
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)

    def _handle_probe(self, body: dict[str, Any]) -> dict[str, Any]:
        cfg = StudioConfig.load(self.ctx.state_dir)
        target = str(body.get("target") or "all").strip().lower()
        smoke = bool(body.get("smoke_chat", False))
        results: dict[str, Any] = {"ok": True}

        if target in ("qwen", "all"):
            q_base = str(body.get("qwen_api_base") or cfg.qwen_api_base).strip()
            q_key = str(body.get("qwen_api_key") or cfg.qwen_api_key).strip()
            q_model = str(body.get("qwen_model") or cfg.qwen_model).strip()
            try:
                results["qwen"] = probe_tunnel(
                    q_base, q_key, q_model, smoke_chat=smoke, timeout=12.0
                )
            except Exception as exc:  # noqa: BLE001
                results["qwen"] = {"ok": False, "api_base": q_base, "error": str(exc)}

        if target in ("system1", "all"):
            s1_url = str(body.get("system1_url") if "system1_url" in body else cfg.system1_url).strip()
            if not s1_url:
                results["system1"] = {
                    "ok": True,
                    "mode": "heuristic-fallback",
                    "note": "Using built-in <1ms heuristic System-1 watchdog",
                }
            else:
                t0 = time.perf_counter()
                try:
                    req = urllib.request.Request(
                        f"{s1_url.rstrip('/')}/models",
                        headers={"Accept": "application/json"},
                        method="GET",
                    )
                    with _open_url(req, timeout=5.0, retries=1) as resp:
                        mbody = json.loads(resp.read().decode("utf-8"))
                    models = [m.get("id", "") for m in mbody.get("data", []) if isinstance(m, dict)]
                    results["system1"] = {
                        "ok": True,
                        "url": s1_url,
                        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "available_models": models,
                    }
                except Exception as exc:  # noqa: BLE001
                    results["system1"] = {
                        "ok": False,
                        "url": s1_url,
                        "fallback": "heuristic-system1 (<1ms built-in)",
                        "error": str(exc),
                    }

        if target in ("frontier", "all"):
            resolved = cfg.resolve_frontier()
            prov = str(body.get("frontier_provider") or resolved["provider"]).strip()
            if prov in ("solo", "carbon-bridge"):
                results["frontier"] = {
                    "ok": True,
                    "provider": prov,
                    "note": "Zero external Frontier API key required",
                }
            else:
                f_base = str(body.get("frontier_api_base") or resolved["api_base"]).strip()
                f_key = str(body.get("frontier_api_key") or resolved["api_key"]).strip()
                f_model = str(body.get("frontier_model") or resolved["model"]).strip()
                if not f_key:
                    results["frontier"] = {
                        "ok": False,
                        "provider": prov,
                        "error": f"No API key configured ({resolved['api_key_source']})",
                    }
                else:
                    try:
                        results["frontier"] = probe_tunnel(
                            f_base, f_key, f_model, smoke_chat=False, timeout=10.0
                        )
                    except Exception as exc:  # noqa: BLE001
                        results["frontier"] = {"ok": False, "api_base": f_base, "error": str(exc)}

        return results

    def _stream_run_sse(self, rec: RunRecord, *, since: int = 0) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        cursor = since
        try:
            while True:
                with rec.cond:
                    while cursor >= len(rec.events) and rec.status == "running":
                        rec.cond.wait(timeout=12.0)
                        if cursor >= len(rec.events) and rec.status == "running":
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                    batch = list(rec.events[cursor:])
                    cursor += len(batch)
                    terminal = rec.status != "running" and cursor >= len(rec.events)
                    summary = None
                for ev in batch:
                    chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                if batch:
                    self.wfile.flush()
                if terminal:
                    summary = rec.to_summary()
                    end_frame = f"event: end\ndata: {json.dumps(summary, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(end_frame)
                    self.wfile.flush()
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


def _pick_port(host: str, preferred: int, *, strict: bool = False) -> int:
    candidates = [preferred] if strict else [*range(preferred, preferred + 25), 0]
    last_err: OSError | None = None
    for port in candidates:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return int(sock.getsockname()[1])
            except OSError as exc:
                last_err = exc
                continue
    assert last_err is not None
    raise last_err


def create_ui_server(
    *,
    state_dir: Path | str = Path(".fh2"),
    host: str = "127.0.0.1",
    port: int = 7860,
    strict_port: bool = False,
    default_workdir: Path | None = None,
    worker_backend_factory: Callable[[StudioConfig], ChatBackend] | None = None,
    frontier_backend_factory: Callable[[StudioConfig, dict[str, str], Path], Any] | None = None,
) -> StudioHTTPServer:
    chosen_port = _pick_port(host, port, strict=strict_port)
    ctx = StudioContext(
        state_dir=state_dir,
        default_workdir=default_workdir,
        bound_host=host,
        worker_backend_factory=worker_backend_factory,
        frontier_backend_factory=frontier_backend_factory,
    )
    return StudioHTTPServer((host, chosen_port), StudioRequestHandler, ctx)


def run_ui_server(
    *,
    state_dir: Path | str = Path(".fh2"),
    host: str = "127.0.0.1",
    port: int = 7860,
    open_browser: bool = True,
    strict_port: bool = False,
    default_workdir: Path | None = None,
) -> int:
    httpd = create_ui_server(
        state_dir=state_dir,
        host=host,
        port=port,
        strict_port=strict_port,
        default_workdir=default_workdir,
    )
    actual_host, actual_port = httpd.server_address[:2]
    browser_host = "127.0.0.1" if actual_host in ("0.0.0.0", "") else actual_host
    url = f"http://{browser_host}:{actual_port}"

    print("=" * 68)
    print(f" FreeHand x Harness² (`fh2` v{__version__}) — Localhost Web Studio")
    print("=" * 68)
    print(f"  URL       : {url}")
    print(f"  State Dir : {Path(state_dir).resolve()}")
    print("  Runtime   : Pure Python stdlib HTTP + SSE (Zero Electron / $0 macOS fee)")
    print("  Stop      : Press Ctrl+C in this terminal")
    print("=" * 68, flush=True)

    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[fh2 ui] Shutting down Localhost Web Studio...", file=sys.stderr)
    finally:
        httpd.server_close()
    return 0

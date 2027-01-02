"""Zero-dependency pure-Python Stdio MCP Server (`fh2 mcp`) for Antigravity, Claude Code, and Codex.

Allows any MCP-capable Frontier Coding Agent (Antigravity, Claude Code, OpenAI Codex, Cursor)
to act directly as the **Microsoft FreeHand Frontier Orchestrator** using its existing subscription
while delegating heavy file reading, editing, and test-fix loops to local/Colab `Qwen4-35B-A3B`
running inside Google `Harness²` (`c1..c8`) + local `LFM3-1.7B` System-1 bounds detection.

Supports both:
  - Newline-delimited JSON-RPC 2.0 (MCP stdio 2024-11-05 / 2025-03-26)
  - `Content-Length:` header-framed JSON-RPC 2.0
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO

from . import __version__
from .config import StudioConfig
from .quorum import QuorumStore
from .qwen_worker import ChatBackend, CodingChunk, OpenAICompatibleQwenBackend, QwenCodingWorker
from .router import route_task
from .surface import ensure_seed_harness
from .system_one import SystemOneEngine
from .tunnel import TunnelConfig, probe_tunnel


def execute_compact_dispatch(
    *,
    state_dir: Path | str,
    title: str,
    instruction: str,
    workdir: Path | str = ".",
    target_files: list[str] | None = None,
    expected_files: list[str] | None = None,
    verify_cmd: str = "",
    difficulty: str = "medium",
    category: str = "general",
    max_turns: int | None = None,
    reasoning_effort: str = "",
    require_verify_run: bool = True,
    archive: bool = True,
    modulator_enabled: bool = True,
    worker_backend: ChatBackend | None = None,
) -> dict[str, Any]:
    """Run an atomic coding chunk on Qwen4-35B-A3B (`Harness²`) and return a lean ~250-token digest.

    Saves the full worker trajectory to `<state_dir>/last_trajectories/<chunk_id>.md` on disk so the
    calling Frontier agent (Antigravity / Claude Code / Codex) keeps 85-95% of its context window free.
    """
    root = Path(state_dir).resolve()
    store = QuorumStore(root)
    scfg = StudioConfig.load(root)

    if worker_backend is None:
        tcfg = scfg.to_tunnel_config()
        try:
            tcfg = TunnelConfig.load(root)
        except FileNotFoundError:
            pass
        worker_backend = OpenAICompatibleQwenBackend(tcfg)

    worker = QwenCodingWorker(worker_backend, store.active_harness_dir)
    sys1 = SystemOneEngine.from_url(
        scfg.system1_url or None,
        mode=scfg.system1_mode,
        model=scfg.system1_model,
    )

    wd = Path(workdir).expanduser().resolve()
    chunk_id = f"chunk-{uuid.uuid4().hex[:8]}"
    prof = route_task(instruction, difficulty=difficulty, category=category)

    eff = reasoning_effort.strip() if reasoning_effort else prof.reasoning_effort
    turns_budget = int(max_turns) if max_turns else prof.max_turns_chunk1

    chunk = CodingChunk(
        chunk_id=chunk_id,
        title=title,
        instruction=instruction,
        workdir=str(wd),
        target_files=list(target_files or []),
        verify_cmd=verify_cmd,
        max_turns=turns_budget,
        reasoning_effort=eff,
        expected_files=list(expected_files or []),
        require_verify_run=require_verify_run,
        max_tokens=prof.max_tokens,
        reasoning_schedule=prof.reasoning_schedule,
        gen_high_turns=prof.gen_high_turns,
        fix_high_turns=prof.fix_high_turns,
        min_reasoning_effort=prof.min_reasoning_effort,
        system_one=sys1,
        modulator_enabled=modulator_enabled,
    )
    if archive and wd.is_dir():
        store.archive_chunk(chunk, wd)

    res = worker.execute_chunk(chunk)

    traj_dir = root / "last_trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    traj_file = traj_dir / f"{chunk_id}.md"
    traj_file.write_text(res.trajectory, encoding="utf-8")

    diff_stat = ""
    if wd.is_dir() and (wd / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "diff", "--stat"],
                cwd=str(wd),
                capture_output=True,
                text=True,
                timeout=10,
                errors="replace",
            )
            diff_stat = (proc.stdout or "").strip()[:1000]
        except Exception:  # noqa: BLE001
            diff_stat = ""

    return {
        "chunk_id": res.chunk_id,
        "ok": res.ok,
        "verified": res.verified,
        "escalate_requested": res.escalate_requested,
        "turns": res.turns,
        "tool_calls": res.tool_calls,
        "qwen_tokens": res.prompt_tokens + res.completion_tokens,
        "wall_s": res.wall_s,
        "modified_files": res.modified_files,
        "summary": res.summary[:900],
        "verify_exit_code": res.verify_exit_code,
        "verify_output_tail": (res.verify_output or "")[-900:],
        "git_diff_stat": diff_stat,
        "error": res.error,
        "harness_version": f"v{store.current_version()}",
        "detected_stacks": (res.modulator_summary or {}).get("detected_stacks", []),
        "modulator_events": (res.modulator_summary or {}).get("events", []),
        "trajectory_file": str(traj_file),
    }


MCP_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "fh2_doctor",
        "description": (
            "Check FreeHand x Harness² (`fh2`) readiness: active Harness² c1..c8 version, "
            "quorum vote buckets, and live health of the local/Colab Qwen4-35B-A3B coding worker."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ping": {
                    "type": "boolean",
                    "description": "Probe live HTTP `/v1/models` on Qwen4 and LFM3 endpoints.",
                }
            },
        },
    },
    {
        "name": "fh2_connect",
        "description": "Configure and verify the local (`llama-server` / Ollama) or Colab Qwen4-35B-A3B endpoint.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_base": {
                    "type": "string",
                    "description": "OpenAI-compatible `/v1` URL, e.g. `http://127.0.0.1:18080/v1`.",
                },
                "api_key": {"type": "string", "description": "Optional Bearer token (default: `none`)."},
                "model": {"type": "string", "description": "Model ID (default: `qwen4-35b-a3b`)."},
            },
            "required": ["api_base"],
        },
    },
    {
        "name": "fh2_dispatch",
        "description": (
            "Delegate an atomic, verifiable coding chunk to the local/Colab Qwen4-35B-A3B worker "
            "running inside Google Harness² (c1..c8 AST hooks + local LFM3 System-1 drift bounds). "
            "Returns a compact ~250-token digest so you save 85-95% of frontier context tokens."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short 3-8 word chunk title."},
                "instruction": {
                    "type": "string",
                    "description": "Atomic coding specification naming exact files, symbols, edge cases, and expected behavior.",
                },
                "workdir": {"type": "string", "description": "Absolute or relative workspace directory path."},
                "target_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Relative source file paths Qwen4 should inspect/edit.",
                },
                "verify_cmd": {
                    "type": "string",
                    "description": "Shell test/verification command Qwen4 must pass (e.g. `pytest -q tests/test_x.py`).",
                },
                "difficulty": {
                    "type": "string",
                    "enum": ["easy", "medium", "hard"],
                    "description": "Task complexity tier for reasoning & turn-budget routing.",
                },
                "max_turns": {"type": "integer", "description": "Optional turn cap override (default auto-routed 10-16)."},
            },
            "required": ["title", "instruction", "workdir"],
        },
    },
    {
        "name": "fh2_vote",
        "description": (
            "Cast a Frontier vote on a recurring Qwen4 worker weakness to evolve its Google Harness² "
            "tree (`c1..c8`). Once a feature exceeds 3 votes (4+), Harness² runs Propose-Probe-Compose "
            "verification and promotes `active_harness` to `v{N+1}`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "component": {
                    "type": "string",
                    "enum": [
                        "system_prompt",
                        "guardrails",
                        "memory",
                        "tool_guidance",
                        "skills",
                        "scripts",
                        "subagents",
                        "hooks",
                    ],
                },
                "feature": {"type": "string", "description": "Short snake_case feature slug."},
                "proposal": {"type": "string", "description": "Concrete guardrail, skill, or hook change to synthesize."},
                "chunk_id": {"type": "string", "description": "Optional chunk_id that exposed this harness issue."},
            },
            "required": ["component", "feature", "proposal"],
        },
    },
    {
        "name": "fh2_witness",
        "description": (
            "Run an isolated Adversarial Witness Check on uncommitted workspace changes inside a "
            "disposable temporary copy. Replays any breaking probe in a second untouched copy and "
            "reports `reproduced_failure: true` ONLY for genuinely reproduced bugs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "workdir": {"type": "string", "description": "Workspace directory path."},
                "task": {"type": "string", "description": "Task specification / guarantees to probe."},
                "verify_cmd": {"type": "string", "description": "Optional baseline test command."},
                "allow_clean_tree": {"type": "boolean", "description": "Run even when git diff is empty."},
            },
            "required": ["workdir", "task"],
        },
    },
]


class FH2MCPServer:
    """Pure-stdlib MCP JSON-RPC 2.0 server."""

    def __init__(
        self,
        state_dir: Path | str = Path(".fh2"),
        *,
        worker_backend: ChatBackend | None = None,
    ):
        self.state_dir = Path(state_dir).resolve()
        self.worker_backend = worker_backend

    def handle_request(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = str(msg.get("method") or "")
        req_id = msg.get("id")

        # Notifications have no `id` and expect no response frame
        if req_id is None:
            return None

        try:
            if method == "initialize":
                params = msg.get("params") or {}
                client_proto = str(params.get("protocolVersion") or "2024-11-05")
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": client_proto,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "freehand-harness2", "version": __version__},
                    },
                }
            if method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS_SCHEMA}}
            if method == "tools/call":
                params = msg.get("params") or {}
                tname = str(params.get("name") or "")
                targs = params.get("arguments") or {}
                payload, is_err = self._call_tool(tname, targs)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "isError": is_err,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
            }

    def _call_tool(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        from .cli import collect_doctor_report

        if name == "fh2_doctor":
            return collect_doctor_report(self.state_dir, ping=bool(args.get("ping", True))), False

        if name == "fh2_connect":
            api_base = str(args["api_base"]).rstrip("/")
            api_key = str(args.get("api_key") or "none")
            model = str(args.get("model") or "qwen4-35b-a3b")
            info = probe_tunnel(api_base, api_key, model, smoke_chat=False, timeout=20.0)
            tcfg = TunnelConfig(api_base=api_base, api_key=api_key, model=model, verified_at=time.time())
            tcfg.save(self.state_dir)
            scfg = StudioConfig.load(self.state_dir)
            scfg.qwen_api_base = api_base
            scfg.qwen_api_key = api_key
            scfg.qwen_model = model
            scfg.save(self.state_dir)
            ensure_seed_harness(self.state_dir / "active_harness")
            return {"ok": True, "connected": api_base, "probe": info}, False

        if name == "fh2_dispatch":
            digest = execute_compact_dispatch(
                state_dir=self.state_dir,
                title=str(args["title"]),
                instruction=str(args["instruction"]),
                workdir=str(args.get("workdir") or "."),
                target_files=list(args.get("target_files") or []),
                verify_cmd=str(args.get("verify_cmd") or ""),
                difficulty=str(args.get("difficulty") or "medium"),
                max_turns=int(args["max_turns"]) if args.get("max_turns") else None,
                worker_backend=self.worker_backend,
            )
            return digest, not bool(digest.get("ok"))

        if name == "fh2_vote":
            store = QuorumStore(self.state_dir)
            outcome = store.cast_vote(
                component=str(args["component"]),
                feature=str(args["feature"]),
                proposal=str(args["proposal"]),
                chunk_id=str(args.get("chunk_id") or ""),
                voter_model="mcp-host-frontier",
                worker_backend=self.worker_backend,
                auto_evolve=True,
            )
            return outcome.to_dict(), False

        if name == "fh2_witness":
            from .witness import run_witness_check

            w_backend = self.worker_backend
            if w_backend is None:
                scfg = StudioConfig.load(self.state_dir)
                tcfg = scfg.to_tunnel_config()
                try:
                    tcfg = TunnelConfig.load(self.state_dir)
                except FileNotFoundError:
                    pass
                w_backend = OpenAICompatibleQwenBackend(tcfg)
            wres = run_witness_check(
                workdir=str(args.get("workdir") or "."),
                task=str(args["task"]),
                witness_backend=w_backend,
                verify_cmd=str(args.get("verify_cmd") or ""),
                allow_clean_tree=bool(args.get("allow_clean_tree", False)),
            )
            return wres.to_dict(), not wres.ok

        return {"ok": False, "error": f"Unknown tool: {name}"}, True


def _read_mcp_frame(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    """Read either newline-delimited JSON-RPC or Content-Length framed JSON-RPC."""
    while True:
        first = stream.readline()
        if not first:
            return None, "newline"
        stripped = first.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8")), "framed"
        return json.loads(stripped.decode("utf-8")), "newline"


def _write_mcp_frame(stream: BinaryIO, payload: dict[str, Any], mode: str) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if mode == "framed":
        stream.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def run_mcp_stdio_server(state_dir: Path | str = Path(".fh2")) -> int:
    srv = FH2MCPServer(state_dir=state_dir)
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        msg, mode = _read_mcp_frame(stdin)
        if msg is None:
            break
        resp = srv.handle_request(msg)
        if resp is not None:
            _write_mcp_frame(stdout, resp, mode)
    return 0

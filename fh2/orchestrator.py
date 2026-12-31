"""Microsoft FreeHand Frontier Orchestrator Launcher (Single-Model Mode).

Runs the genuine Microsoft `FreeHand` runtime (`vendor/FreeHand/src/freehand/runtime/agent.py`)
with its ~200-word minimalist prompt, single `bash` tool, self-editable `transcript.json`,
and token/cost `meter`.

The frontier model (default: Gemini Carbon `gemini-4-carbon`, or OpenAI / Anthropic / Vertex)
orchestrates coding tasks by breaking them into atomic chunks for `Qwen4-35B-A3B` via `fh2 dispatch`
and votes on Harness² improvements via `fh2 vote`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import PACKAGE_ROOT, VENDOR_FREEHAND_SRC

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "gemini": {
        "provider": "openai-chat",
        "api_base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GEMINI_API_KEY",
        "auth": "api_key",
        "model": "gemini-4-carbon",
    },
    "vertex": {
        "provider": "openai-chat",
        "api_base": "",  # populated from VERTEX_REGION / VERTEX_PROJECT if used
        "api_key_env": "",
        "auth": "google",
        "model": "google/gemini-4-carbon",
    },
    "openai": {
        "provider": "openai-responses",
        "api_base": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "auth": "auto",
        "model": "gpt-6-astra",
    },
    "anthropic": {
        "provider": "anthropic",
        "api_base": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "auth": "api_key",
        "model": "claude-opus-5-5",
    },
}


@dataclass
class FreeHandSessionSpec:
    task: str
    workdir: Path
    state_dir: Path = Path(".fh2")
    preset: str = "gemini"
    model: str | None = None
    api_base: str | None = None
    api_key_env: str | None = None
    max_turns: int = 40
    max_cost_usd: float | None = 5.0
    reasoning_effort: str = "high"


def build_orchestrator_task(user_task: str, workdir: Path, state_dir: Path) -> str:
    """Short factual environment brief placed in FreeHand's `task.md` (preserving FreeHand's ~200w prompt.md)."""
    fh2_cmd = f"{sys.executable} -m fh2 --state-dir {state_dir.resolve()}"
    return (
        f"# Goal\n{user_task.strip()}\n\n"
        f"# Workspace & Local Qwen4-35B-A3B Worker (`Harness²`)\n"
        f"- Project workspace: `{workdir.resolve()}`\n"
        f"- PYTHONPATH includes `{PACKAGE_ROOT}` so `{fh2_cmd}` works from any directory.\n"
        f"- Delegate bite-sized, verifiable coding chunks to the local Qwen4-35B-A3B worker (`Harness²`):\n"
        f"  `{fh2_cmd} dispatch --title \"<short title>\" --workdir \"{workdir.resolve()}\" "
        f"--files \"<comma_files>\" --verify \"<pytest_or_cmd>\" --instruction \"<atomic spec>\"`\n"
        f"- Inspect active Harness² components & quorum votes:\n"
        f"  `{fh2_cmd} status`\n"
        f"- When Qwen4's trace/output shows a recurring harness weakness (e.g. skipped tests, "
        f"bad edits, excessive `<think>` tokens, missing helper script/hook/guardrail), cast a vote:\n"
        f"  `{fh2_cmd} vote --component <guardrails|system_prompt|memory|tool_guidance|skills|scripts|hooks> "
        f"--feature <snake_case_feature_key> --chunk-id <chunk_id> --proposal \"<concrete harness change>\"`\n"
        f"  (Once a feature receives **> 3 votes** [4+], Harness² automatically runs Propose-Probe-Compose "
        f"verification and upgrades Qwen4's active harness if probe pass-rate improves.)\n"
    )


def prepare_freehand_session(spec: FreeHandSessionSpec) -> Path:
    """Materialize a real Microsoft FreeHand `$FREEHAND_SESSION` directory."""
    session_id = time_slug()
    session_dir = spec.state_dir.resolve() / "freehand_sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "log" / "outputs").mkdir(parents=True, exist_ok=True)
    (session_dir / ".state").mkdir(parents=True, exist_ok=True)

    # 1. Exact upstream ~200-word FreeHand prompt.md
    prompt_file = VENDOR_FREEHAND_SRC / "freehand" / "prompt.md"
    if not prompt_file.is_file():
        raise FileNotFoundError(
            f"Optional upstream `vendor/FreeHand` checkout not found at {VENDOR_FREEHAND_SRC}. "
            "Use the built-in `--mode freehand-v5` orchestrator (default) or clone "
            "`https://github.com/microsoft/FreeHand` into `vendor/FreeHand`."
        )
    upstream_prompt = prompt_file.read_text(encoding="utf-8")
    (session_dir / "prompt.md").write_text(upstream_prompt, encoding="utf-8")

    # 2. FreeHand config.json
    base_preset = dict(PROVIDER_PRESETS.get(spec.preset, PROVIDER_PRESETS["gemini"]))
    cfg: dict[str, Any] = {
        "model": spec.model or base_preset["model"],
        "provider": base_preset["provider"],
        "api_base": spec.api_base if spec.api_base is not None else base_preset["api_base"],
        "api_key_env": spec.api_key_env if spec.api_key_env is not None else base_preset["api_key_env"],
        "auth": base_preset["auth"],
        "stream": True,
        "reasoning_effort": spec.reasoning_effort,
        "workdir": str(spec.workdir.resolve()),
        "bash_timeout_s": 180,
        "status_line": True,
        "max_turns": spec.max_turns,
        "max_cost_usd": spec.max_cost_usd,
        "progress_updates": False,
    }
    (session_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # 3. Task description with `fh2 dispatch` & `fh2 vote` pointers
    task_md = build_orchestrator_task(spec.task, spec.workdir, spec.state_dir)
    (session_dir / "task.md").write_text(task_md, encoding="utf-8")
    return session_dir


def run_freehand_orchestrator(spec: FreeHandSessionSpec) -> tuple[int, Path]:
    """Execute the real Microsoft FreeHand agent loop in a subprocess."""
    session_dir = prepare_freehand_session(spec)
    agent_script = VENDOR_FREEHAND_SRC / "freehand" / "runtime" / "agent.py"
    no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    merged_no_proxy = ",".join(filter(None, [no_proxy, "127.0.0.1", "localhost"]))
    env = {
        **os.environ,
        "FREEHAND_SESSION": str(session_dir),
        "NO_PROXY": merged_no_proxy,
        "no_proxy": merged_no_proxy,
        "PYTHONPATH": f"{PACKAGE_ROOT}:{VENDOR_FREEHAND_SRC}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
    }
    proc = subprocess.run([sys.executable, str(agent_script)], env=env, cwd=str(spec.workdir.resolve()))
    return proc.returncode, session_dir


def time_slug() -> str:
    return f"fh-{uuid.uuid4().hex[:10]}"

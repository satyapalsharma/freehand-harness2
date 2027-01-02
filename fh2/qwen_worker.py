"""Harness²-wrapped Qwen4-35B-A3B Coding Worker.

Executes atomic coding chunks inside a staged Harness² c1..c8 component tree:
  - Composes always-on prompt from c1..c4 + skill/subagent/script indexes
  - Stages c7 deterministic scripts into `<workdir>/.fh2_harness/scripts/`
  - Enforces c8 `hooks.json` middleware (`PreToolUse`, `PostToolUse`, `Stop`) inside the tool loop
  - Strips `<think>...</think>` blocks from prior turns to protect L4 24GB KV-cache
  - Emits trajectories in Harness²'s `[ACTION] / [OBSERVATION] / [ERROR]` grammar
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from harness2.core import tree as harness_tree

from .frontier_consult import gate_frontier_consult, make_consult_request
from .modulator import ModulatorSession, format_missing_path_error
from .surface import QWEN_CODING_SURFACE, ensure_seed_harness
from .tunnel import TunnelConfig, _open_url

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
XML_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass
class CodingChunk:
    chunk_id: str
    title: str
    instruction: str
    workdir: str
    target_files: list[str] = field(default_factory=list)
    verify_cmd: str = ""
    domain: str = "coding"
    max_turns: int = 10
    reasoning_effort: str = "low"
    expected_files: list[str] = field(default_factory=list)
    require_verify_run: bool = False
    max_tokens: int | None = None
    max_wall_s: float | None = None
    reasoning_schedule: dict[int, tuple[str, int]] | None = None
    context_compact_tokens: int = 9500
    allowed_tools: list[str] | None = None
    read_only: bool = False
    system_one: Any | None = None
    frontier_consultant: Any | None = None
    max_frontier_consults: int = 0
    auto_consult_on_stall: bool = True
    gen_high_turns: int = 0
    fix_high_turns: int = 0
    min_reasoning_effort: str = "off"
    cmd_runner: Callable[[str, Path, int], tuple[int, str]] | None = None
    drift_watchdog_cb: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None
    drift_check_interval: int = 3
    event_cb: Callable[[dict[str, Any]], None] | None = None
    cancel_event: Any | None = None
    modulator_enabled: bool = True


@dataclass
class ChunkResult:
    chunk_id: str
    ok: bool
    verified: bool
    summary: str
    turns: int
    tool_calls: int
    prompt_tokens: int
    completion_tokens: int
    think_chars: int
    wall_s: float
    verify_exit_code: int | None
    verify_output: str
    modified_files: list[str]
    hook_blocks: int
    harness_dir: str
    trajectory: str
    error: str = ""
    todos: list[dict[str, Any]] = field(default_factory=list)
    escalate_requested: bool = False
    frontier_consults: int = 0
    frontier_prompt_tokens: int = 0
    frontier_completion_tokens: int = 0
    gen_high_turns_used: int = 0
    fix_high_turns_used: int = 0
    modulator_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ChatBackend(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
    ) -> dict[str, Any]:
        """Return OpenAI-shaped response dict with `choices[0].message` and `usage`."""


class OpenAICompatibleQwenBackend:
    """Talks to Qwen4-35B-A3B on Colab L4 (`llama-server` or `Ollama`) over Cloudflare tunnel."""

    def __init__(self, tunnel: TunnelConfig, timeout: float = 180.0, prompt_tools_mode: bool | None = None):
        self.tunnel = tunnel
        self.timeout = timeout
        self.prompt_tools_mode: bool = (
            self._detect_prompt_tools_mode() if prompt_tools_mode is None else bool(prompt_tools_mode)
        )

    def _detect_prompt_tools_mode(self) -> bool:
        """Default to native OpenAI `tools` mode (`llama-server` and upgraded `qwen4-rs` both support it).
        Callers can still pass `prompt_tools_mode=True` explicitly for legacy servers without native `tools`."""
        return False

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        eff = (reasoning_effort or self.tunnel.reasoning_effort or "low").strip().lower()
        # Qwen4-35B-A3B's Jinja template supports: off / none, low, high, xhigh (not "medium")
        if eff == "medium":
            eff = "high"
        payload: dict[str, Any] = {
            "model": self.tunnel.model,
            "messages": messages,
            "temperature": 0.1,
            "min_p": 0.05,
            "repeat_penalty": 1.05,
            "repeat_last_n": 128,
            "max_tokens": int(max_tokens or self.tunnel.max_tokens),
            "reasoning_effort": eff,
            "cache_prompt": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if not self.prompt_tools_mode:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "User-Agent": "freehand-harness2-worker/0.1",
        }
        if self.tunnel.api_key and self.tunnel.api_key != "none":
            headers["Authorization"] = f"Bearer {self.tunnel.api_key}"

        last_err: Exception | None = None
        for attempt in range(3):
            req = urllib.request.Request(
                f"{self.tunnel.api_base.rstrip('/')}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with _open_url(req, timeout=self.timeout) as resp:
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if "text/event-stream" not in ctype:
                        return json.loads(resp.read().decode("utf-8"))
                    return _assemble_chat_sse(resp, max_stream_s=self.timeout)
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (502, 503, 504, 520, 522, 524) and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        assert last_err is not None
        raise last_err


def _assemble_chat_sse(resp: Any, *, max_stream_s: float = 180.0) -> dict[str, Any]:
    """Reassemble streamed OpenAI Chat Completions SSE chunks into a standard response dict."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    model_name = ""
    deadline = time.perf_counter() + max_stream_s

    for raw_line in resp:
        if time.perf_counter() > deadline:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if isinstance(chunk, dict) and chunk.get("error"):
            raise RuntimeError(f"Upstream SSE error from Qwen server: {chunk['error']}")
        if chunk.get("model"):
            model_name = chunk["model"]
        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content_parts.append(str(delta["content"]))
            if delta.get("reasoning_content"):
                reasoning_parts.append(str(delta["reasoning_content"]))
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index") or 0)
                entry = tool_calls_by_idx.setdefault(
                    idx,
                    {
                        "id": tc.get("id") or f"call_{idx}",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    entry["function"]["arguments"] += str(fn["arguments"])

    msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts),
    }
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls_by_idx:
        msg["tool_calls"] = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]

    return {
        "model": model_name,
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        "usage": usage,
    }


WORKER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 file from the workspace with optional 1-based line bounds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact `old_text` with `new_text` in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cmd",
            "description": "Run a shell command in the workspace (e.g. pytest or helper scripts).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "Load step-by-step workflow instructions from `skills/<name>/SKILL.md`.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_todos",
            "description": "Track active task checklist items (`pending`, `in_progress`, `completed`) to prevent multi-turn drift.",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "text": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "completed"],
                                },
                            },
                            "required": ["text", "status"],
                        },
                    }
                },
                "required": ["todos"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_subagent",
            "description": "Invoke an isolated helper subagent defined in `sub_agents/<name>/AGENT.md`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "prompt": {"type": "string"},
                },
                "required": ["name", "prompt"],
            },
        },
    },
]

READ_ONLY_BLOCKED_TOOLS = frozenset({"edit_file", "write_file", "delegate_subagent"})

_MUTATING_SHELL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rm", re.compile(r"(?:^|[;&|(\s])rm\s+")),
    ("mv", re.compile(r"(?:^|[;&|(\s])mv\s+")),
    ("cp", re.compile(r"(?:^|[;&|(\s])cp\s+")),
    ("chmod/chown", re.compile(r"(?:^|[;&|(\s])(?:chmod|chown)\s+")),
    ("mkdir/rmdir/touch", re.compile(r"(?:^|[;&|(\s])(?:mkdir|rmdir|touch|truncate|dd)\s+")),
    ("in-place sed/perl", re.compile(r"(?:^|[;&|(\s])(?:sed|perl)\s+[^\n]*-i")),
    ("tee", re.compile(r"(?:^|[;&|(\s])tee\s+")),
    (
        "mutating git subcommand",
        re.compile(r"(?:^|[;&|(\s])git\s+(?:commit|push|reset|checkout|clean|merge|rebase|apply|add|rm|mv|stash|cherry-pick)\b"),
    ),
    ("package install", re.compile(r"(?:^|[;&|(\s])(?:pip3?|uv\s+pip|npm|pnpm|yarn|brew)\s+install\b")),
    ("python file write", re.compile(r"open\([^)]*['\"][wax+]")),
)


def _detect_mutating_shell_cmd(command: str) -> str | None:
    """Return a reason string if `command` attempts filesystem/git mutation (for read_only sandboxing)."""
    cmd = (command or "").strip()
    for label, pat in _MUTATING_SHELL_PATTERNS:
        if pat.search(cmd):
            return label
    # Strip harmless stderr/devnull redirects before checking for `>` / `>>` file writes
    scrubbed = re.sub(r"\b[0-9]*>&[0-9]+\b", "", cmd)
    scrubbed = re.sub(r"\b[0-9]*>{1,2}\s*/dev/null\b", "", scrubbed)
    if re.search(r"(?:^|[^<])>{1,2}\s*[^&\s]", scrubbed):
        return "shell output redirection (>)"
    return None


CONSULT_FRONTIER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "consult_frontier",
        "description": (
            "Consult the Frontier Architect (Carbon) for a concise surgical hint ONLY after inspecting "
            "files and hitting a genuine algorithmic, domain, or debugging blocker."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Exact question or blocker you need help solving."},
                "error_or_snippet": {"type": "string", "description": "Exact failing output or relevant <=40 lines of code."},
                "tried_so_far": {"type": "string", "description": "What you already inspected and attempted locally."},
            },
            "required": ["question", "tried_so_far"],
        },
    },
}


def _resolve_active_tools(chunk: CodingChunk) -> tuple[list[dict[str, Any]], set[str]]:
    """Apply `read_only` capability sandboxing, `allowed_tools` schema pruning, and gated `consult_frontier`."""
    allowed_set: set[str] | None = set(chunk.allowed_tools) if chunk.allowed_tools is not None else None
    active: list[dict[str, Any]] = []
    names: set[str] = set()
    for tool_def in WORKER_TOOLS:
        tname = str((tool_def.get("function") or {}).get("name") or "")
        if chunk.read_only and tname in READ_ONLY_BLOCKED_TOOLS:
            continue
        if allowed_set is not None and tname not in allowed_set:
            continue
        active.append(tool_def)
        names.add(tname)
    if (
        not chunk.read_only
        and chunk.frontier_consultant is not None
        and chunk.max_frontier_consults > 0
        and (allowed_set is None or "consult_frontier" in allowed_set or True)
    ):
        active.append(CONSULT_FRONTIER_TOOL)
        names.add("consult_frontier")
    return active, names


def compose_system_prompt(tree: harness_tree.Tree) -> str:
    """Assemble Harness² c1..c7 into the active system prompt for Qwen4-35B-A3B."""
    sections = [
        tree.get(rel, "").strip()
        for rel in QWEN_CODING_SURFACE.always_on
        if tree.get(rel, "").strip()
    ]
    skills = harness_tree.skill_names(QWEN_CODING_SURFACE, tree)
    if skills:
        rows = []
        for name in skills:
            body = tree.get(f"skills/{name}/SKILL.md", "")
            m = re.search(r"^description:\s*(.+)$", body[:600], re.M)
            desc = m.group(1).strip() if m else "specialized workflow"
            rows.append(f"- `{name}`: {desc}")
        sections.append("# Available Skills (`load_skill`)\n" + "\n".join(rows))

    subs = harness_tree.subagent_names(QWEN_CODING_SURFACE, tree)
    if subs:
        rows = []
        for name in subs:
            body = tree.get(f"sub_agents/{name}/AGENT.md", "")
            m = re.search(r"^description:\s*(.+)$", body[:600], re.M)
            desc = m.group(1).strip() if m else "delegated helper"
            rows.append(f"- `{name}`: {desc}")
        sections.append("# Available Subagents (`delegate_subagent`)\n" + "\n".join(rows))

    scripts = sorted(
        rel for rel in tree if rel.startswith("scripts/") and rel.endswith(".py")
    )
    if scripts:
        rows = [f"- `python3 .fh2_harness/{rel}`" for rel in scripts]
        sections.append("# Staged Deterministic Helper Scripts\n" + "\n".join(rows))

    return "\n\n".join(sections)


def _compact_old_tool_outputs(messages: list[dict[str, Any]], token_threshold: int = 9500) -> int:
    """Thresholded sliding-window compaction (`fh2 v3`): preserves 100% KV-cache hit rate below
    `token_threshold`, and once exceeded compacts stale (>2 turns old) large tool outputs."""
    est_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
    if (est_chars // 4) < token_threshold:
        return 0
    compacted = 0
    # Keep system (0), initial user (1), and the most recent 6 messages intact
    cutoff = max(2, len(messages) - 6)
    for idx in range(2, cutoff):
        m = messages[idx]
        body = str(m.get("content") or "")
        is_tool_obs = m.get("role") == "tool" or (m.get("role") == "user" and "<tool_response" in body)
        if is_tool_obs:
            if len(body) > 400 and "...[compacted " not in body:
                dropped = len(body) - 350
                m["content"] = f"{body[:240]}\n...[compacted {dropped} chars to preserve KV-cache]...\n{body[-110:]}"
                compacted += 1
    return compacted


def _resolve_turn_budget(
    turn: int,
    base_effort: str,
    base_max_tokens: int | None,
    schedule: dict[int, tuple[str, int]] | None,
    exhaustion_cap: str | None,
) -> tuple[str, int | None]:
    """Compute effective `(reasoning_effort, max_tokens)` for `turn` under Plan-First-Then-Off."""
    eff = base_effort
    mtok = base_max_tokens
    if schedule:
        eligible = [k for k in schedule if int(k) <= turn]
        if eligible:
            eff, mtok = schedule[max(eligible)]
    if exhaustion_cap is not None:
        rank = {"off": 0, "none": 0, "low": 1, "medium": 2, "high": 2, "xhigh": 3}
        if rank.get(eff, 1) > rank.get(exhaustion_cap, 0):
            eff = exhaustion_cap
    return eff, mtok


PROMPT_TOOLS_PROTOCOL = """# Tool Calling Protocol (Mandatory)
You MUST use tools to inspect files, edit code, and run commands. Do NOT just describe steps in text.
To invoke a tool, emit ONLY a `<tool_call>` block with valid JSON containing `"name"` and `"arguments"`, for example:
<tool_call>
{"name": "run_cmd", "arguments": {"command": "ls -la"}}
</tool_call>

Available tools:
- `read_file`: `{"path": "<rel_path>", "start_line": 1, "end_line": 200}`
- `edit_file`: `{"path": "<rel_path>", "old_text": "<exact block>", "new_text": "<replacement>"}`
- `write_file`: `{"path": "<rel_path>", "content": "<full file contents>"}`
- `run_cmd`: `{"command": "<shell cmd>", "timeout_s": 60}`
- `update_todos`: `{"todos": [{"id": "1", "text": "step", "status": "completed"}]}`
- `load_skill`: `{"name": "<skill_name>"}`

Only send a plain reply WITHOUT `<tool_call>` after all target files are created and verified."""


def _extract_tool_calls(msg: dict[str, Any]) -> list[dict[str, Any]]:
    """Support native OpenAI `tool_calls`, closed `<tool_call>{...}</tool_call>`, AND
    unclosed `<tool_call>{...}` emitted when custom servers (`qwen4-rs`) strip the `</tool_call>` stop token."""
    native = msg.get("tool_calls")
    if isinstance(native, list) and native:
        return native
    content = msg.get("content") or ""
    parsed: list[dict[str, Any]] = []

    # 1. Standard closed `<tool_call> ... </tool_call>` blocks
    for idx, match in enumerate(XML_TOOL_RE.finditer(content), 1):
        try:
            obj = json.loads(match.group(1))
            name = obj.get("name")
            args = obj.get("arguments", {})
            if isinstance(name, str):
                parsed.append(
                    {
                        "id": f"xml_call_{idx}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args if isinstance(args, str) else json.dumps(args),
                        },
                    }
                )
        except json.JSONDecodeError:
            continue
    if parsed:
        return parsed

    # 2. Fallback for unclosed `<tool_call>\n{...}` (e.g. `qwen4-rs` stopping on `</tool_call>`)
    decoder = json.JSONDecoder()
    pos = 0
    call_idx = 0
    while True:
        tag_at = content.find("<tool_call>", pos)
        if tag_at == -1:
            break
        brace_at = content.find("{", tag_at + len("<tool_call>"))
        if brace_at == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(content, brace_at)
            pos = end_pos
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                call_idx += 1
                args = obj.get("arguments", {})
                parsed.append(
                    {
                        "id": f"xml_call_{call_idx}",
                        "type": "function",
                        "function": {
                            "name": obj["name"],
                            "arguments": args if isinstance(args, str) else json.dumps(args),
                        },
                    }
                )
        except json.JSONDecodeError:
            # Capture truncated JSON so malformed-arg recovery still fires cleanly
            call_idx += 1
            snippet = content[brace_at : brace_at + 400]
            m_name = re.search(r'"name"\s*:\s*"([^"]+)"', snippet)
            parsed.append(
                {
                    "id": f"xml_call_{call_idx}",
                    "type": "function",
                    "function": {
                        "name": m_name.group(1) if m_name else "unknown",
                        "arguments": snippet,
                    },
                }
            )
            break
    return parsed


class QwenCodingWorker:
    """Executes atomic CodingChunks with Qwen4-35B-A3B under a live Harness² component tree."""

    def __init__(self, backend: ChatBackend, harness_dir: Path | str):
        self.backend = backend
        self.harness_dir = ensure_seed_harness(harness_dir)

    def _stage_harness(self, workdir: Path, tree: harness_tree.Tree) -> Path:
        staged = workdir / ".fh2_harness"
        if staged.exists():
            shutil.rmtree(staged)
        staged.mkdir(parents=True, exist_ok=True)
        for rel, content in tree.items():
            if rel.startswith("scripts/") and rel.endswith(".py"):
                dst = staged / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")
        return staged

    def _run_hooks(
        self,
        tree: harness_tree.Tree,
        event: str,
        workdir: Path,
        *,
        tool_name: str = "",
        extra_env: dict[str, str] | None = None,
    ) -> list[str]:
        raw = tree.get("hooks.json", "").strip()
        if not raw:
            return []
        try:
            hooks_doc = json.loads(raw).get("hooks", {})
        except json.JSONDecodeError:
            return []
        failures: list[str] = []
        for entry in hooks_doc.get(event, []):
            matcher = str(entry.get("matcher", "")).strip()
            if matcher and tool_name and not re.search(matcher, tool_name):
                continue
            for hook in entry.get("hooks", []):
                if hook.get("type") != "command":
                    continue
                cmd = str(hook.get("command", "")).strip()
                if not cmd:
                    continue
                env = {**os.environ, "FH2_EVENT": event, "FH2_TOOL": tool_name}
                if extra_env:
                    env.update(extra_env)
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=str(workdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode != 0:
                    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[:1200]
                    failures.append(f"[{event} hook failed: `{cmd}` (exit {proc.returncode})]\n{out}")
        return failures

    def _safe_path(self, workdir: Path, rel: str) -> Path:
        norm = str(rel).strip()
        # Container-mounted repos expose `workdir` as `/testbed`; map `/testbed/...` cleanly inside sandbox
        if workdir.name == "testbed":
            if norm == "/testbed":
                norm = "."
            elif norm.startswith("/testbed/"):
                norm = norm[len("/testbed/") :]
        candidate = (workdir / norm).resolve()
        root = workdir.resolve()
        if candidate != root and root not in candidate.parents:
            raise ValueError(f"Path '{rel}' escapes workspace {root}")
        return candidate

    def _exec_tool(
        self,
        name: str,
        args: dict[str, Any],
        workdir: Path,
        tree: harness_tree.Tree,
        modified: set[str],
        depth: int,
        *,
        read_only: bool = False,
        allowed_tool_names: set[str] | None = None,
        todos_state: list[dict[str, Any]] | None = None,
        cmd_runner: Callable[[str, Path, int], tuple[int, str]] | None = None,
    ) -> str:
        if read_only and name in READ_ONLY_BLOCKED_TOOLS:
            return f"ERROR: tool `{name}` is disabled in read_only sandbox mode."
        if allowed_tool_names is not None and name not in allowed_tool_names:
            return f"ERROR: tool `{name}` is not enabled for this chunk (allowed: {sorted(allowed_tool_names)})."

        if name == "update_todos":
            raw_todos = args.get("todos")
            if not isinstance(raw_todos, list):
                return "ERROR: `todos` must be a list of {id, text, status} objects."
            normalized: list[dict[str, Any]] = []
            for idx, item in enumerate(raw_todos, 1):
                if not isinstance(item, dict):
                    continue
                status = str(item.get("status") or "pending").strip().lower()
                if status not in ("pending", "in_progress", "completed"):
                    status = "pending"
                normalized.append(
                    {
                        "id": str(item.get("id") or idx),
                        "text": str(item.get("text") or "").strip(),
                        "status": status,
                    }
                )
            if todos_state is not None:
                todos_state[:] = normalized
            done_n = sum(1 for t in normalized if t["status"] == "completed")
            lines = [f"- [{t['status']}] ({t['id']}) {t['text']}" for t in normalized]
            return f"OK: todos updated ({done_n}/{len(normalized)} completed)\n" + "\n".join(lines)

        if name == "read_file":
            p = self._safe_path(workdir, str(args["path"]))
            if not p.is_file():
                return format_missing_path_error(workdir, str(args["path"]))
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            s = max(1, int(args.get("start_line") or 1))
            e = min(len(lines), int(args.get("end_line") or len(lines)))
            numbered = [f"{i:4d}: {lines[i - 1]}" for i in range(s, e + 1)]
            out = "\n".join(numbered) or "(empty file)"
            if len(out) > 6000:
                out = (
                    out[:4000]
                    + f"\n...[truncated {len(out) - 5500} chars out of {len(lines)} lines; "
                    f"pass start_line/end_line or inspect via python3 in run_cmd]...\n"
                    + out[-1500:]
                )
            return out

        if name == "edit_file":
            p = self._safe_path(workdir, str(args["path"]))
            if not p.is_file():
                return format_missing_path_error(workdir, str(args["path"]))
            src = p.read_text(encoding="utf-8")
            old_t = str(args["old_text"])
            new_t = str(args["new_text"])
            count = src.count(old_t)
            if count == 0:
                src_lines = src.splitlines()
                old_lines = old_t.splitlines() or [old_t]
                win = max(1, min(len(src_lines), len(old_lines) + 4))
                best_ratio = 0.0
                best_start = 0
                probe_txt = "\n".join(old_lines[:12])
                for i in range(0, max(1, len(src_lines) - win + 1)):
                    cand_txt = "\n".join(src_lines[i : i + min(win, 12)])
                    r = difflib.SequenceMatcher(None, probe_txt, cand_txt).ratio()
                    if r > best_ratio:
                        best_ratio = r
                        best_start = i
                hint = ""
                if src_lines and best_ratio >= 0.35:
                    s_ln = max(1, best_start)
                    e_ln = min(len(src_lines), best_start + win + 2)
                    snippet = "\n".join(f"{ln_no:4d}: {src_lines[ln_no - 1]}" for ln_no in range(s_ln, e_ln + 1))
                    hint = f"\nClosest lines in `{args['path']}` (lines {s_ln}-{e_ln}):\n{snippet}"
                return (
                    "ERROR: `old_text` not found in file. Match exact whitespace/lines or use `write_file` "
                    f"for small files.{hint}"
                )
            if count > 1:
                return f"ERROR: `old_text` matched {count} times; include more surrounding context."
            p.write_text(src.replace(old_t, new_t, 1), encoding="utf-8")
            modified.add(str(p.relative_to(workdir.resolve())))
            return f"OK: updated {args['path']}"

        if name == "write_file":
            p = self._safe_path(workdir, str(args["path"]))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args["content"]), encoding="utf-8")
            modified.add(str(p.relative_to(workdir.resolve())))
            return f"OK: wrote {args['path']} ({len(str(args['content']))} chars)"

        if name == "run_cmd":
            cmd_str = str(args["command"])
            if read_only:
                reason = _detect_mutating_shell_cmd(cmd_str)
                if reason:
                    return f"ERROR: command blocked in read_only sandbox mode ({reason}): {cmd_str}"
            timeout_s = min(180, max(5, int(args.get("timeout_s") or 60)))
            if cmd_runner is not None:
                rc, combined = cmd_runner(cmd_str, workdir, timeout_s)
                combined = (combined or "").strip()
            else:
                proc = subprocess.run(
                    cmd_str,
                    shell=True,
                    cwd=str(workdir),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                rc = proc.returncode
                combined = ((proc.stdout or "") + (proc.stderr or "")).strip()
            if len(combined) > 8000:
                combined = combined[:4000] + "\n...[truncated]...\n" + combined[-3500:]
            return f"exit_code={rc}\n{combined}"

        if name == "load_skill":
            skill = str(args["name"]).strip()
            rel = f"skills/{skill}/SKILL.md"
            if rel not in tree:
                return f"ERROR: unknown skill {skill!r}"
            return tree[rel]

        if name == "delegate_subagent":
            if depth >= 1:
                return "ERROR: nested subagent delegation is disabled."
            sub = str(args["name"]).strip()
            rel = f"sub_agents/{sub}/AGENT.md"
            if rel not in tree:
                return f"ERROR: unknown subagent {sub!r}"
            sub_chunk = CodingChunk(
                chunk_id=f"sub-{sub}",
                title=f"Subagent {sub}",
                instruction=f"{tree[rel]}\n\nSubtask:\n{args['prompt']}",
                workdir=str(workdir),
                max_turns=5,
            )
            sub_res = self._execute_internal(sub_chunk, tree, depth=depth + 1)
            return f"Subagent `{sub}` finished (ok={sub_res.ok}):\n{sub_res.summary}"

        return f"ERROR: unknown tool {name!r}"

    def execute_chunk(self, chunk: CodingChunk, *, harness_override: Path | None = None) -> ChunkResult:
        active_dir = Path(harness_override) if harness_override else Path(self.harness_dir)
        tree = harness_tree.read_tree(QWEN_CODING_SURFACE, active_dir)
        return self._execute_internal(chunk, tree, active_dir=active_dir, depth=0)

    def _execute_internal(
        self,
        chunk: CodingChunk,
        tree: harness_tree.Tree,
        *,
        active_dir: Path | None = None,
        depth: int = 0,
    ) -> ChunkResult:
        workdir = Path(chunk.workdir).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        staged = self._stage_harness(workdir, tree)
        t0 = time.perf_counter()

        prompt_tools_mode = bool(getattr(self.backend, "prompt_tools_mode", False))
        active_tools, active_tool_names = _resolve_active_tools(chunk)
        sys_prompt = compose_system_prompt(tree)
        if chunk.read_only:
            sys_prompt += (
                "\n\n# Capability Sandbox: READ-ONLY\n"
                "You are running in strict READ-ONLY mode. You may inspect files and run non-mutating "
                "read/test inspection commands only. Never modify files or git state."
            )
        if "consult_frontier" in active_tool_names:
            sys_prompt += (
                f"\n\n# Frontier Consultation (`consult_frontier`, budget: {chunk.max_frontier_consults})\n"
                "If you hit a hard algorithmic, mathematical, protocol, or debugging blocker AFTER inspecting "
                "workspace files and testing locally, call `consult_frontier(question, error_or_snippet, tried_so_far)` "
                "to get a concise surgical hint from the Frontier Architect (Carbon). Do NOT call it on Turn 1."
            )
        if prompt_tools_mode:
            sys_prompt = f"{sys_prompt}\n\n{PROMPT_TOOLS_PROTOCOL}"
        user_parts = [f"## Chunk `{chunk.chunk_id}`: {chunk.title}", chunk.instruction.strip()]
        if chunk.target_files:
            user_parts.append("Target files: " + ", ".join(f"`{f}`" for f in chunk.target_files))
        if chunk.verify_cmd:
            user_parts.append(f"Verification command to run before finishing: `{chunk.verify_cmd}`")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

        traj_lines: list[str] = []
        modified: set[str] = set()
        todos_state: list[dict[str, Any]] = []
        recent_action_sigs: list[str] = []
        recent_error_msgs: list[str] = []
        last_turn_clean_cmd = False
        escalate_requested = False
        frontier_consults_used = 0
        frontier_prompt_tokens = 0
        frontier_completion_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        think_chars = 0
        tool_calls_count = 0
        hook_blocks = 0
        final_summary = ""
        err_msg = ""

        effort = chunk.reasoning_effort
        if "reasoning_effort: medium" in tree.get("guardrails.md", "").lower():
            effort = "high"

        dirty_since_last_cmd = False
        ran_any_cmd = False
        post_edit_clean_cmds = 0
        untested_stop_blocked_once = False
        unfinished_todo_blocked_once = False
        last_tool_sig: tuple[str, str] | None = None
        exhaustion_cap: str | None = None
        last_bounds_nudge_turn = -10
        phase = "generate"  # "generate" | "fix"
        gen_high_rem = max(0, int(chunk.gen_high_turns))
        fix_high_rem = max(0, int(chunk.fix_high_turns))
        gen_high_used = 0
        fix_high_used = 0
        min_eff = (chunk.min_reasoning_effort or "off").strip().lower()
        eff_rank = {"off": 0, "none": 0, "low": 1, "medium": 2, "high": 2, "xhigh": 3}

        def _emit(ev_type: str, **payload: Any) -> None:
            if chunk.event_cb is not None and depth == 0:
                try:
                    chunk.event_cb(
                        {
                            "source": "worker",
                            "type": ev_type,
                            "chunk_id": chunk.chunk_id,
                            "ts": time.time(),
                            **payload,
                        }
                    )
                except Exception:  # noqa: BLE001
                    pass

        _emit(
            "worker_start",
            title=chunk.title,
            workdir=str(workdir),
            target_files=list(chunk.target_files),
            verify_cmd=chunk.verify_cmd,
            max_turns=chunk.max_turns,
        )

        modulator = ModulatorSession.for_workspace(
            workdir,
            enabled=bool(chunk.modulator_enabled and not chunk.read_only and depth == 0),
        )
        if modulator.stacks:
            _emit("modulator_init", stacks=modulator.stacks)

        try:
            for turn in range(1, chunk.max_turns + 1):
                if chunk.cancel_event is not None and getattr(chunk.cancel_event, "is_set", lambda: False)():
                    err_msg = "Cancelled by user"
                    final_summary = err_msg
                    traj_lines.append(f"[ERROR]\n{err_msg}")
                    _emit("worker_cancelled", turn=turn)
                    break
                if chunk.max_wall_s and (time.perf_counter() - t0) >= chunk.max_wall_s:
                    err_msg = f"max_wall_s ({chunk.max_wall_s:.0f}s) reached at turn {turn - 1}"
                    final_summary = err_msg
                    traj_lines.append(f"[ERROR]\n{err_msg}")
                    break

                if chunk.context_compact_tokens > 0:
                    _compact_old_tool_outputs(messages, token_threshold=chunk.context_compact_tokens)

                # Phase-aware dual Generate/Fix high-thinking quota (`fh2 v4.3`)
                if chunk.gen_high_turns > 0 or chunk.fix_high_turns > 0:
                    if phase == "fix" and fix_high_rem > 0:
                        turn_effort = "high"
                        turn_max_tokens = max(4096, int(chunk.max_tokens or 4096))
                        fix_high_rem -= 1
                        fix_high_used += 1
                    elif phase == "generate" and gen_high_rem > 0:
                        turn_effort = "high"
                        turn_max_tokens = max(4096, int(chunk.max_tokens or 4096))
                        gen_high_rem -= 1
                        gen_high_used += 1
                    else:
                        turn_effort, turn_max_tokens = _resolve_turn_budget(
                            turn, effort, chunk.max_tokens, chunk.reasoning_schedule, None
                        )
                        if eff_rank.get(turn_effort, 0) < eff_rank.get(min_eff, 0):
                            turn_effort = min_eff
                    if exhaustion_cap is not None and eff_rank.get(turn_effort, 1) > eff_rank.get(exhaustion_cap, 0):
                        turn_effort = exhaustion_cap
                else:
                    turn_effort, turn_max_tokens = _resolve_turn_budget(
                        turn, effort, chunk.max_tokens, chunk.reasoning_schedule, exhaustion_cap
                    )
                    if exhaustion_cap is None and eff_rank.get(turn_effort, 0) < eff_rank.get(min_eff, 0):
                        turn_effort = min_eff

                if isinstance(self.backend, OpenAICompatibleQwenBackend) and turn_max_tokens:
                    resp = self.backend.complete(
                        messages, active_tools, reasoning_effort=turn_effort, max_tokens=turn_max_tokens
                    )
                else:
                    resp = self.backend.complete(messages, active_tools, reasoning_effort=turn_effort)
                usage = resp.get("usage") or {}
                msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
                raw_content = str(msg.get("content") or "")
                reasoning_field = str(msg.get("reasoning_content") or "")
                turn_think_chars = len(reasoning_field)
                for m in THINK_RE.finditer(raw_content):
                    turn_think_chars += len(m.group(0))
                think_chars += turn_think_chars

                clean_content = THINK_RE.sub("", raw_content).strip()
                tcalls = _extract_tool_calls(msg)

                p_tok = int(usage.get("prompt_tokens") or 0)
                c_tok = int(usage.get("completion_tokens") or 0)
                if p_tok == 0 and c_tok == 0:
                    # Fallback for streaming servers (e.g. qwenv5e) that omit final SSE usage chunks
                    p_chars = sum(len(json.dumps(m, default=str)) for m in messages) + len(
                        json.dumps(active_tools, default=str)
                    )
                    c_chars = len(raw_content) + len(reasoning_field) + len(json.dumps(tcalls, default=str))
                    p_tok = max(1, p_chars // 4)
                    c_tok = max(1, c_chars // 4)
                prompt_tokens += p_tok
                completion_tokens += c_tok
                _emit(
                    "worker_turn",
                    turn=turn,
                    max_turns=chunk.max_turns,
                    reasoning_effort=turn_effort,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    think_chars=turn_think_chars,
                    tool_count=len(tcalls),
                    preview=clean_content[:260] if not tcalls else "",
                )

                # Thinking-exhaustion guard (`fh2 v2.1/v3`): if model spent >1800 chars inside <think>
                # without emitting ANY tool call or text answer, downgrade reasoning_effort immediately!
                if not tcalls and not clean_content and turn_think_chars > 1800 and turn < chunk.max_turns:
                    prev_eff = turn_effort
                    next_eff = "low" if prev_eff in ("high", "xhigh", "medium") else "off"
                    exhaustion_cap = next_eff
                    effort = next_eff
                    hook_blocks += 1
                    nudge = (
                        f"[Thinking-exhaustion guard] Previous turn exhausted its token budget inside "
                        f"internal reasoning ({turn_think_chars} chars, `reasoning_effort={prev_eff}`) without "
                        f"calling a tool. Reasoning effort downgraded to `{next_eff}` — immediately emit a "
                        f"concrete tool call (`write_file`, `edit_file`, or `run_cmd`) now."
                    )
                    traj_lines.append(f"[ERROR]\n{nudge}")
                    messages.append({"role": "assistant", "content": "(reasoning budget exhausted)"})
                    messages.append({"role": "user", "content": nudge})
                    continue

                if not tcalls:
                    stop_failures = self._run_hooks(
                        tree,
                        "Stop",
                        workdir,
                        extra_env={
                            "FH2_VERIFY_CMD": chunk.verify_cmd,
                            "FH2_EXPECTED_FILES": ":".join(chunk.expected_files),
                        },
                    )
                    if chunk.expected_files:
                        for exp_path in chunk.expected_files:
                            ep = Path(exp_path) if Path(exp_path).is_absolute() else (workdir / exp_path)
                            if not ep.exists():
                                stop_failures.append(
                                    f"[Deliverable gate] Expected target path `{ep}` does not exist yet."
                                )
                            elif ep.is_file() and ep.stat().st_size == 0:
                                stop_failures.append(
                                    f"[Deliverable gate] Expected target file `{ep}` is empty (0 bytes)."
                                )
                    if (
                        chunk.require_verify_run
                        and not untested_stop_blocked_once
                        and (dirty_since_last_cmd or not ran_any_cmd)
                    ):
                        untested_stop_blocked_once = True
                        stop_failures.append(
                            "[Verification gate] You have not executed `run_cmd` after your latest edits "
                            "(or at all). Run at least one `run_cmd` verification check inspecting outputs "
                            "and edge cases before finishing."
                        )
                    if (
                        chunk.require_verify_run
                        and not unfinished_todo_blocked_once
                        and todos_state
                        and any(t.get("status") != "completed" for t in todos_state)
                    ):
                        unfinished_todo_blocked_once = True
                        open_items = [t["text"] for t in todos_state if t.get("status") != "completed"]
                        stop_failures.append(
                            "[Todo gate] Uncompleted checklist items remain: "
                            + "; ".join(open_items[:5])
                            + ". Finish them and mark completed via `update_todos` before stopping."
                        )
                    mod_refusals = modulator.check_finish_gates(modified)
                    if mod_refusals:
                        stop_failures.extend(mod_refusals)
                        _emit("modulator_finish_held", refusals=mod_refusals, turn=turn)
                    if stop_failures and turn < chunk.max_turns:
                        hook_blocks += len(stop_failures)
                        feedback = "\n\n".join(stop_failures)
                        traj_lines.append(f"[ERROR]\n{feedback}")
                        messages.append({"role": "assistant", "content": clean_content or "(attempted stop)"})
                        messages.append(
                            {
                                "role": "user",
                                "content": f"Stop hook blocked completion. Fix before finishing:\n{feedback}",
                            }
                        )
                        continue
                    final_summary = clean_content or "Completed chunk."
                    traj_lines.append(f"[ACTION] Final reply\n[OBSERVATION]\n{final_summary}")
                    break

                # Strip <think> blocks from stored assistant message so KV-cache stays lean
                if prompt_tools_mode:
                    call_blocks = []
                    for tc in tcalls:
                        fn = tc.get("function") or {}
                        a_raw = fn.get("arguments") or "{}"
                        try:
                            a_obj = json.loads(a_raw) if isinstance(a_raw, str) else a_raw
                        except json.JSONDecodeError:
                            a_obj = {"_truncated": str(a_raw)[:120]}
                        call_blocks.append(
                            "<tool_call>\n"
                            + json.dumps({"name": fn.get("name", ""), "arguments": a_obj}, ensure_ascii=False)
                            + "\n</tool_call>"
                        )
                    messages.append({"role": "assistant", "content": "\n".join(call_blocks)})
                else:
                    clean_XML_stripped = XML_TOOL_RE.sub("", clean_content).strip()
                    messages.append(
                        {
                            "role": "assistant",
                            "content": clean_XML_stripped or None,
                            "tool_calls": tcalls,
                        }
                    )

                tool_response_blocks: list[str] = []
                last_turn_clean_cmd = False
                for tc in tcalls:
                    tool_calls_count += 1
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = (
                            json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        )
                    except json.JSONDecodeError as exc:
                        # Sanitize malformed arguments in history so llama-server's Jinja `| fromjson` never 500s
                        fn["arguments"] = json.dumps({"_malformed_json_truncated": str(raw_args)[:200]})
                        obs = f"ERROR: invalid JSON tool arguments (likely truncated): {exc}"
                        traj_lines.append(f"[ACTION] {tname}({str(raw_args)[:160]})\n[ERROR]\n{obs}")
                        if prompt_tools_mode:
                            tool_response_blocks.append(f"<tool_response name=\"{tname}\">\n{obs}\n</tool_response>")
                        else:
                            messages.append(
                                {"role": "tool", "tool_call_id": tc.get("id", "call"), "content": obs}
                            )
                        continue

                    pre_errs = self._run_hooks(tree, "PreToolUse", workdir, tool_name=tname)
                    if pre_errs:
                        hook_blocks += len(pre_errs)
                        obs = "\n".join(pre_errs)
                        traj_lines.append(f"[ACTION] {tname}({json.dumps(parsed_args)})\n[ERROR]\n{obs}")
                    else:
                        try:
                            if tname == "consult_frontier":
                                q_txt = str(parsed_args.get("question") or "")
                                err_snip = str(parsed_args.get("error_or_snippet") or "")
                                tried_txt = str(parsed_args.get("tried_so_far") or "")
                                if chunk.frontier_consultant is None or "consult_frontier" not in active_tool_names:
                                    obs = "ERROR: `consult_frontier` is not enabled for this chunk."
                                else:
                                    allowed_c, block_reason = gate_frontier_consult(
                                        system_one=chunk.system_one,
                                        question=q_txt,
                                        tried_so_far=tried_txt,
                                        turn=turn,
                                        tool_calls_so_far=tool_calls_count - 1,
                                        consults_used=frontier_consults_used,
                                        max_consults=chunk.max_frontier_consults,
                                    )
                                    if not allowed_c:
                                        obs = f"ERROR: {block_reason}"
                                    else:
                                        creq = make_consult_request(
                                            chunk_id=chunk.chunk_id,
                                            question=q_txt,
                                            error_or_snippet=err_snip,
                                            tried_so_far=tried_txt,
                                            workdir=str(workdir),
                                            turn=turn,
                                        )
                                        cresp = chunk.frontier_consultant.consult(creq)
                                        if cresp.ok:
                                            frontier_consults_used += 1
                                            frontier_prompt_tokens += int(cresp.prompt_tokens)
                                            frontier_completion_tokens += int(cresp.completion_tokens)
                                            obs = (
                                                f"[FRONTIER ARCHITECT ADVICE ({cresp.provider}, "
                                                f"consult {frontier_consults_used}/{chunk.max_frontier_consults})]\n"
                                                f"{cresp.advice}"
                                            )
                                        else:
                                            obs = f"ERROR: Frontier consultation unavailable: {cresp.blocked_reason}"
                            else:
                                obs = self._exec_tool(
                                    tname,
                                    parsed_args,
                                    workdir,
                                    tree,
                                    modified,
                                    depth,
                                    read_only=chunk.read_only,
                                    allowed_tool_names=active_tool_names,
                                    todos_state=todos_state,
                                    cmd_runner=chunk.cmd_runner,
                                )
                                if tname in ("edit_file", "write_file") and obs.startswith("OK:"):
                                    dirty_since_last_cmd = True
                                    post_edit_clean_cmds = 0
                                    rel_p = str(parsed_args.get("path") or "").lstrip("./")
                                    # Modulator `tool_result` file detectors (EOF truncation + stack obligations)
                                    written_file = self._safe_path(workdir, str(parsed_args.get("path") or ""))
                                    if written_file.is_file():
                                        mod_notes = modulator.on_file_written(
                                            rel_p or written_file.name,
                                            written_file.read_text(encoding="utf-8", errors="replace"),
                                        )
                                        if mod_notes:
                                            obs += "\n" + "\n".join(mod_notes)
                                            _emit("modulator_notice", turn=turn, notes=mod_notes)
                                    # Hygiene guardrail 1: warn immediately if worker modifies repo test files
                                    # when target_files are strictly source files (avoids SWE-bench test_patch conflicts).
                                    target_has_tests = any(
                                        ("test" in Path(tf).parts or Path(tf).name.startswith("test_"))
                                        for tf in (chunk.target_files or [])
                                    )
                                    if (
                                        rel_p
                                        and chunk.target_files
                                        and not target_has_tests
                                        and (
                                            rel_p.startswith(("tests/", "testing/"))
                                            or "/tests/" in rel_p
                                            or Path(rel_p).name.startswith("test_")
                                        )
                                    ):
                                        obs += (
                                            f"\n[HARNESS GUARDRAIL: Do NOT modify existing test file `{rel_p}` in git. "
                                            f"Revert it with `git checkout -- {rel_p}` and run repros via `python3 -c` or `/tmp/`.]"
                                        )
                                    elif (
                                        tname == "write_file"
                                        and rel_p
                                        and "/" not in rel_p
                                        and rel_p.startswith(("tmp", "repro", "_test"))
                                    ):
                                        obs += (
                                            f"\n[HARNESS GUARDRAIL: Delete temporary repo-root file `{rel_p}` "
                                            "before finishing (or place temp scripts under `/tmp/`).]"
                                        )
                                elif tname == "run_cmd":
                                    cmd_rc_ok = obs.startswith("exit_code=0")
                                    cmd_notes = modulator.on_cmd_result(
                                        str(parsed_args.get("command") or ""),
                                        0 if cmd_rc_ok else 1,
                                        obs,
                                    )
                                    empty_pytest_sel = any("pytest-empty-selection" in n for n in cmd_notes)
                                    if not empty_pytest_sel:
                                        ran_any_cmd = True
                                        dirty_since_last_cmd = False
                                    if cmd_notes:
                                        obs += "\n" + "\n".join(cmd_notes)
                                        _emit("modulator_notice", turn=turn, notes=cmd_notes)
                        except Exception as exc:  # noqa: BLE001
                            obs = f"ERROR: {type(exc).__name__}: {exc}"

                        sig = (tname, json.dumps(parsed_args, sort_keys=True))
                        recent_action_sigs.append(f"{tname}({sig[1][:160]})")
                        is_cmd_fail = (
                            tname == "run_cmd"
                            and (
                                ("exit_code=" in obs and not obs.startswith("exit_code=0"))
                                or any(k in obs for k in ("Traceback (most recent", "AssertionError", "FAILED "))
                            )
                        )
                        if obs.startswith("ERROR:") or is_cmd_fail:
                            recent_error_msgs.append(obs[:240])
                            if is_cmd_fail and phase == "generate" and chunk.fix_high_turns > 0:
                                # Unlock dedicated Fix-phase high-thinking quota right when debugging begins!
                                phase = "fix"
                        elif (
                            tname == "run_cmd"
                            and obs.startswith("exit_code=0")
                            and "[MODULATOR · pytest-empty-selection]" not in obs
                        ):
                            # Clean passing command clears stale prior errors (`fh2 v4.4`: stops false bounds escalations!)
                            last_turn_clean_cmd = True
                            recent_error_msgs.clear()
                            if modified and not dirty_since_last_cmd:
                                post_edit_clean_cmds += 1
                            if phase == "fix":
                                # Clean pass after fix -> stop burning fix_high_turns on final summary
                                phase = "generate"
                                gen_high_rem = 0
                        if sig == last_tool_sig:
                            obs += (
                                "\n[HARNESS HINT: Identical consecutive tool call detected. "
                                "Do not repeat the same call; move to the next step or adjust strategy.]"
                            )
                        last_tool_sig = sig

                        if turn == chunk.max_turns - 1:
                            obs += (
                                "\n[HARNESS NOTICE: 1 turn remaining — complete final verification or "
                                "send your concise completion summary on the next turn.]"
                            )
                        elif (
                            modified
                            and last_turn_clean_cmd
                            and not dirty_since_last_cmd
                            and (
                                post_edit_clean_cmds >= 1
                                or turn >= max(4, chunk.max_turns - 2)
                                or (
                                    chunk.max_wall_s is not None
                                    and (time.perf_counter() - t0) >= max(60.0, chunk.max_wall_s - 110.0)
                                )
                            )
                        ):
                            obs += (
                                "\n[HARNESS WRAP-UP: Your source edits are applied and your verification command "
                                "exited 0. Stop running redundant checks and return your concise final summary now.]"
                            )

                        post_errs = self._run_hooks(tree, "PostToolUse", workdir, tool_name=tname)
                        if post_errs:
                            hook_blocks += len(post_errs)
                            obs = obs + "\n\n" + "\n".join(post_errs)

                        tag = "[ERROR]" if obs.startswith("ERROR:") or post_errs else "[OBSERVATION]"
                        traj_lines.append(
                            f"[ACTION] {tname}({json.dumps(parsed_args, ensure_ascii=False)})\n"
                            f"{tag}\n{obs[:4000]}"
                        )

                    _emit(
                        "worker_tool",
                        turn=turn,
                        tool=tname,
                        args_preview=json.dumps(parsed_args, ensure_ascii=False)[:240],
                        ok=not obs.startswith("ERROR:"),
                        obs_preview=obs[:420],
                        modified_files=sorted(modified),
                    )
                    if prompt_tools_mode:
                        tool_response_blocks.append(f"<tool_response name=\"{tname}\">\n{obs}\n</tool_response>")
                    else:
                        messages.append(
                            {"role": "tool", "tool_call_id": tc.get("id", "call"), "content": obs}
                        )
                if prompt_tools_mode and tool_response_blocks:
                    messages.append({"role": "user", "content": "\n\n".join(tool_response_blocks)})

                # Live System-1 `[bounds]` loop / thrashing guard (`fh2 v4`):
                # Only invoke when an actual stall signal exists (repeated/oscillating action OR >=3 errors),
                # never interrupting healthy builders on Turn 1-4!
                repeated_loop = (
                    len(recent_action_sigs) >= 2 and recent_action_sigs[-1] == recent_action_sigs[-2]
                ) or (
                    len(recent_action_sigs) >= 4
                    and recent_action_sigs[-1] == recent_action_sigs[-3]
                    and recent_action_sigs[-2] == recent_action_sigs[-4]
                )
                # Quorum-graduated guardrail (`guardrails.md::edit_by_turn_4_nudge`):
                # When target_files are provided and 0 edits exist by turn 4, inject a $0 deterministic
                # nudge BEFORE Qwen4 wastes turns 5-6 on redundant reading/grepping!
                if (
                    depth == 0
                    and chunk.target_files
                    and not modified
                    and turn == 4
                    and turn < chunk.max_turns
                ):
                    nudge4 = (
                        "[HARNESS GUARDRAIL: edit_by_turn_4_nudge]\n"
                        f"You are on turn 4/{chunk.max_turns} with 0 edits made. "
                        f"Stop redundant grepping/reading and apply your first surgical edit to "
                        f"{chunk.target_files[:4]} on this turn, then verify immediately via `run_cmd`."
                    )
                    traj_lines.append(f"[OBSERVATION]\n{nudge4}")
                    messages.append({"role": "user", "content": nudge4})

                # fh2 v5.2 Auto-Finish Early Exit: stop burning turns 7-10 on redundant checks
                # once source edits are in place and >=2 consecutive post-edit commands exited 0
                # AND no Modulator stack obligations or regressed green-checkpoints remain open!
                has_open_regression = any(
                    r.ever_passed and not r.last_passed for r in modulator.checkpoints.values()
                )
                if (
                    depth == 0
                    and modified
                    and last_turn_clean_cmd
                    and not dirty_since_last_cmd
                    and not modulator.open_stack_obligations
                    and not has_open_regression
                    and post_edit_clean_cmds >= 2
                    and turn >= 5
                ):
                    final_summary = (
                        f"Auto-finished cleanly at turn {turn}/{chunk.max_turns} after edits to "
                        f"{sorted(modified)} and {post_edit_clean_cmds} passing verification runs."
                    )
                    traj_lines.append(f"[OBSERVATION]\n[HARNESS EARLY-FINISH] {final_summary}")
                    break

                # fh2 v5.2 Passive Drift Watchdog (Local LFM3-1.7B -> wakes FreeHand ONLY on genuine drift).
                # Respect turn-4 `$0` `edit_by_turn_4_nudge`: periodic checks start at turn 5 (5, 8, 11...),
                # while real loops / >=2 errors still trigger immediately from turn 3 onward!
                periodic_check = turn >= 5 and ((turn - 5) % max(1, chunk.drift_check_interval) == 0)
                if (
                    chunk.drift_watchdog_cb is not None
                    and turn >= 3
                    and turn < chunk.max_turns
                    and (
                        periodic_check
                        or repeated_loop
                        or len(recent_error_msgs) >= 2
                    )
                ):
                    snap = {
                        "chunk_id": chunk.chunk_id,
                        "title": chunk.title,
                        "turn": turn,
                        "max_turns": chunk.max_turns,
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                        "modified_files": sorted(modified),
                        "recent_actions": list(recent_action_sigs[-6:]),
                        "recent_errors": list(recent_error_msgs[-4:]),
                        "repeated_loop": repeated_loop,
                        "tests_green": last_turn_clean_cmd and not dirty_since_last_cmd,
                        "dirty_since_last_cmd": dirty_since_last_cmd,
                        "ran_any_cmd": ran_any_cmd,
                        "workdir": str(workdir),
                    }
                    try:
                        wd_action = chunk.drift_watchdog_cb(snap)
                    except Exception:  # noqa: BLE001
                        wd_action = None
                    if isinstance(wd_action, dict):
                        act = str(wd_action.get("action") or "").strip().lower()
                        if act == "wrap_up" and wd_action.get("guidance"):
                            wrap_msg = f"[LOCAL WATCHDOG READY]\n{str(wd_action['guidance']).strip()}"
                            traj_lines.append(f"[OBSERVATION]\n{wrap_msg}")
                            messages.append({"role": "user", "content": wrap_msg})
                            continue
                        if act == "steer" and wd_action.get("guidance"):
                            recent_error_msgs.clear()
                            steer_msg = (
                                "[FREEHAND ORCHESTRATOR STEER]\n"
                                f"{str(wd_action['guidance']).strip()}\n\n"
                                "Follow this redirect immediately and verify via `run_cmd`."
                            )
                            traj_lines.append(f"[OBSERVATION]\n{steer_msg}")
                            messages.append({"role": "user", "content": steer_msg})
                            continue
                        if act == "abort":
                            escalate_requested = True
                            err_msg = str(wd_action.get("reason") or f"FreeHand orchestrator aborted chunk at turn {turn}")
                            final_summary = err_msg
                            traj_lines.append(f"[OBSERVATION]\n[FREEHAND ABORT] {err_msg}")
                            break

                if (
                    chunk.drift_watchdog_cb is None
                    and chunk.system_one is not None
                    and not last_turn_clean_cmd
                    and (repeated_loop or len(recent_error_msgs) >= 3)
                ):
                    try:
                        bdec = chunk.system_one.decide_bounds(
                            recent_actions=recent_action_sigs,
                            recent_errors=recent_error_msgs,
                            turn=turn,
                            max_turns=chunk.max_turns,
                        )
                    except Exception:  # noqa: BLE001
                        bdec = None
                    if bdec is not None and not bdec.deferred:
                        if bdec.choice == "escalate" and (len(recent_error_msgs) >= 3 or (repeated_loop and turn >= 4)):
                            escalate_requested = True
                            err_msg = (
                                f"System-1 [bounds] requested escalation at turn {turn} "
                                f"(conf={bdec.confidence:.2f}, {bdec.rationale})"
                            )
                            final_summary = err_msg
                            traj_lines.append(f"[ERROR]\n[SYSTEM-1 BOUNDS] {err_msg}")
                            break
                        if bdec.choice in ("switch_strategy", "escalate") and (turn - last_bounds_nudge_turn) >= 2:
                            last_bounds_nudge_turn = turn
                            rem_c = chunk.max_frontier_consults - frontier_consults_used
                            auto_advice_injected = False
                            if (
                                chunk.auto_consult_on_stall
                                and chunk.frontier_consultant is not None
                                and rem_c > 0
                                and turn >= 3
                                and turn <= max(3, chunk.max_turns - 2)
                                and (chunk.max_wall_s is None or (time.perf_counter() - t0) < chunk.max_wall_s - 75.0)
                            ):
                                # Harness-triggered Auto-Consult (`fh2 v4.3`): overcomes small-model overconfidence
                                # by proactively requesting a surgical ~350-token Frontier hint on real stalls!
                                code_snips: list[str] = []
                                for mrel in sorted(modified)[:2]:
                                    mp = workdir / mrel
                                    if mp.is_file():
                                        code_snips.append(f"--- {mrel} ---\n" + mp.read_text(encoding="utf-8", errors="replace")[:1200])
                                creq = make_consult_request(
                                    chunk_id=chunk.chunk_id,
                                    question=(
                                        f"Worker stalled at turn {turn}/{chunk.max_turns} on `{chunk.title}` "
                                        f"({bdec.rationale}). Identify the exact root cause and surgical fix."
                                    ),
                                    error_or_snippet=(
                                        "Recent errors:\n"
                                        + "\n".join(recent_error_msgs[-3:])
                                        + ("\n\nModified files:\n" + "\n".join(code_snips) if code_snips else "")
                                    ),
                                    tried_so_far="Recent actions: " + " -> ".join(recent_action_sigs[-5:]),
                                    workdir=str(workdir),
                                    turn=turn,
                                )
                                cresp = chunk.frontier_consultant.consult(creq)
                                if cresp.ok:
                                    frontier_consults_used += 1
                                    frontier_prompt_tokens += int(cresp.prompt_tokens)
                                    frontier_completion_tokens += int(cresp.completion_tokens)
                                    auto_advice_injected = True
                                    # Clear stale errors so we never double-fire a 2nd consult while worker applies fix #1
                                    recent_error_msgs.clear()
                                    nudge_msg = (
                                        f"[FRONTIER ARCHITECT AUTO-INTERVENTION ({cresp.provider}, "
                                        f"consult {frontier_consults_used}/{chunk.max_frontier_consults})]\n"
                                        f"{cresp.advice}\n\n"
                                        "Apply this surgical fix immediately and verify via `run_cmd`."
                                    )
                                    traj_lines.append(f"[OBSERVATION]\n{nudge_msg}")
                                    messages.append({"role": "user", "content": nudge_msg})
                            if not auto_advice_injected:
                                consult_hint = ""
                                if chunk.frontier_consultant is not None and rem_c > 0:
                                    consult_hint = (
                                        f" You have {rem_c} `consult_frontier` call(s) available — send your exact "
                                        "failing error/code snippet and what you tried to get a surgical Frontier hint."
                                    )
                                nudge_msg = (
                                    f"[SYSTEM-1 BOUNDS HINT] Detected stalled progress ({bdec.rationale}). "
                                    "Stop repeating failing attempts; change approach, inspect the exact error, "
                                    f"or rewrite the failing section cleanly.{consult_hint}"
                                )
                                traj_lines.append(f"[OBSERVATION]\n{nudge_msg}")
                                messages.append({"role": "user", "content": nudge_msg})
            else:
                err_msg = f"max_turns ({chunk.max_turns}) reached without final reply"
                final_summary = err_msg
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}: {exc}"
            final_summary = f"Worker failed: {err_msg}"
            traj_lines.append(f"[ERROR]\n{err_msg}")
        finally:
            if depth == 0 and staged.exists():
                shutil.rmtree(staged, ignore_errors=True)

        # Independent authoritative verification check after worker finishes
        verify_code: int | None = None
        verify_out = ""
        verified = True
        if depth == 0 and chunk.verify_cmd:
            if chunk.cmd_runner is not None:
                verify_code, raw_vout = chunk.cmd_runner(chunk.verify_cmd, workdir, 90)
                verify_out = (raw_vout or "").strip()[:4000]
                verified = verify_code == 0
            else:
                vproc = subprocess.run(
                    chunk.verify_cmd,
                    shell=True,
                    cwd=str(workdir),
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                verify_code = vproc.returncode
                verify_out = ((vproc.stdout or "") + (vproc.stderr or "")).strip()[:4000]
                verified = vproc.returncode == 0
            traj_lines.append(
                f"[ACTION] Verify `{chunk.verify_cmd}`\n"
                f"{'[OBSERVATION]' if verified else '[ERROR]'}\n"
                f"exit_code={verify_code}\n{verify_out}"
            )
            _emit(
                "worker_verify",
                verify_cmd=chunk.verify_cmd,
                exit_code=verify_code,
                verified=verified,
                output_preview=verify_out[:600],
            )

        ok = (not err_msg) and verified and (not escalate_requested)
        _emit(
            "worker_done",
            ok=ok,
            verified=verified,
            turns=turn if "turn" in locals() else 0,
            tool_calls=tool_calls_count,
            modified_files=sorted(modified),
            wall_s=round(time.perf_counter() - t0, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            summary=final_summary[:450],
            error=err_msg,
        )
        return ChunkResult(
            chunk_id=chunk.chunk_id,
            ok=ok,
            verified=verified,
            summary=final_summary,
            turns=turn if "turn" in locals() else 0,
            tool_calls=tool_calls_count,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            think_chars=think_chars,
            wall_s=round(time.perf_counter() - t0, 2),
            verify_exit_code=verify_code,
            verify_output=verify_out,
            modified_files=sorted(modified),
            hook_blocks=hook_blocks,
            harness_dir=str(active_dir or self.harness_dir),
            trajectory="\n\n".join(traj_lines),
            error=err_msg,
            todos=todos_state,
            escalate_requested=escalate_requested,
            frontier_consults=frontier_consults_used,
            frontier_prompt_tokens=frontier_prompt_tokens,
            frontier_completion_tokens=frontier_completion_tokens,
            gen_high_turns_used=gen_high_used,
            fix_high_turns_used=fix_high_used,
            modulator_summary=modulator.summary_dict(),
        )

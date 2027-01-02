"""fh2 v5: True Microsoft FreeHand Low-Interference Frontier Orchestrator (Option A).

Faithfully implements Microsoft FreeHand's minimal architecture:
  1. ~170-word minimalist prompt (zero rigid hard-coded workflow rules).
  2. Single `bash` tool + thin `fh2` primitives (`dispatch`, `steer`, `vote`, `done`).
  3. Self-editable `transcript.json` written after every turn and re-read before the next turn
     (FreeHand can compact/prune its own context to keep frontier token cost tiny).
  4. Exact 3-tier token & savings `meter` appended after every turn:
     Frontier (FreeHand) + Local Qwen4-35B-A3B (Harness²) + Local LFM3-1.7B Watchdog ($0).

Low-Interference Passive Watchdog Pattern:
  - FreeHand runs at START (inspects repo via bash, decomposes into bite-sized chunk(s),
    dispatches to Qwen4-35B-A3B inside Harness²) and then SLEEPS at 0 frontier tokens.
  - Local fine-tuned `LFM3-1.7B` ($0) passively monitors Qwen4's tool stream & `git diff`.
    - Healthy progress -> FreeHand stays asleep (0 frontier tokens!).
    - Genuine semantic drift / wrong-file edit / read-only wandering -> LFM3 wakes FreeHand
      with a compact <=180-token drift digest (NEVER Qwen4's raw 80k trajectory).
      FreeHand decides freely: `steer` (2-line redirect), `abort` & redispatch, or `vote`
      on a Harness² upgrade (>3 votes auto-evolves `.fh2/active_harness/`).
  - FreeHand wakes at END with stateless fresh eyes (`git diff` + verify output) to sign off
    or dispatch a surgical fix chunk.

Pluggable Frontier Backends (Option A):
  - `CarbonBridgeFreeHandBackend` (default): file-queue bridge to Antigravity Carbon
    (`.fh2/freehand_queue/turn_<session>_<n>.json` <-> `resp_<session>_<n>.json`), zero API key!
  - `OpenAICompatibleFreeHandBackend`: drop-in Gemini / OpenAI / ClinePass API backend.
  - `CallbackFreeHandBackend`: in-process Python callback for deterministic tests.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .quorum import QuorumStore
from .qwen_worker import ChatBackend, CodingChunk, QwenCodingWorker
from .router import route_task
from .system_one import SystemOneEngine
from .tunnel import _open_url
from .witness import replay_witness_probe, run_witness_check

FREEHAND_V5_PROMPT = """You are a frontier coding orchestrator running inside a minimal FreeHand loop.
Nothing else is hard-coded for you: how you plan, inspect, delegate, steer, and verify is yours to decide.

You have a fast local coding worker (`Qwen4-35B-A3B` inside `Harness²`) and an always-on local `$0` `LFM3-1.7B` drift watchdog.
Your goal: achieve frontier-level accuracy while saving >95% of frontier tokens by letting Qwen4 do the heavy reading, editing, and test iteration while you stay brief and surgical.

Actions (return a single JSON object per turn):
1. `{"action": "bash", "cmd": "<shell command>"}` — quick repo inspection, `git diff`, or targeted test verification.
2. `{"action": "dispatch", "title": "<short>", "instruction": "<atomic spec with exact files/symbols/repro>", "files": ["..."], "verify": "<cmd>", "max_turns": 14}` — delegate a chunk to Qwen4 (you sleep at 0 tokens while Qwen4 runs; LFM3 wakes you ONLY on real drift or completion).
3. `{"action": "steer", "guidance": "<2-4 line surgical redirect>"}` — redirect an active drifting worker without restarting it.
4. `{"action": "abort", "reason": "<why>"}` — stop a drifting worker so you can redispatch cleanly.
5. `{"action": "vote", "component": "<guardrails|system_prompt|memory|tool_guidance|skills|scripts|hooks>", "feature": "<snake_case>", "proposal": "<concrete Harness² improvement>"}` — vote on a recurring worker weakness (>3 votes auto-evolves Harness²).
6. `{"action": "done", "summary": "<concise final summary>"}` — finish after verifying `git diff` & tests.

Your editable context lives in `{transcript_path}`. You may edit/shorten it via `bash` at any time; the framework re-reads it every turn.
After every turn, the framework appends a 1-line 3-tier token & savings meter."""


@dataclass
class FreeHandMeter:
    turns: int = 0
    frontier_prompt_tokens: int = 0
    frontier_completion_tokens: int = 0
    qwen_prompt_tokens: int = 0
    qwen_completion_tokens: int = 0
    lfm3_total_tokens: int = 0
    chunks_dispatched: int = 0
    drift_wakeups: int = 0
    steers_sent: int = 0
    votes_cast: int = 0
    witness_checks: int = 0
    witness_failures_caught: int = 0
    started_at: float = field(default_factory=time.perf_counter)

    @property
    def frontier_total_tokens(self) -> int:
        return self.frontier_prompt_tokens + self.frontier_completion_tokens

    @property
    def qwen_total_tokens(self) -> int:
        return self.qwen_prompt_tokens + self.qwen_completion_tokens

    @property
    def total_tokens(self) -> int:
        return self.frontier_total_tokens + self.qwen_total_tokens + self.lfm3_total_tokens

    @property
    def frontier_tokens_saved_pct(self) -> float:
        tot = self.total_tokens
        if tot <= 0:
            return 100.0
        return round(100.0 * (1.0 - self.frontier_total_tokens / tot), 2)

    def format_line(self, ctx_chars: int) -> str:
        elapsed = time.perf_counter() - self.started_at
        return (
            f"[meter turn={self.turns} ctx~{max(1, ctx_chars // 4)}t "
            f"frontier={self.frontier_total_tokens}t qwen={self.qwen_total_tokens}t "
            f"lfm3={self.lfm3_total_tokens}t saved={self.frontier_tokens_saved_pct:.2f}% "
            f"chunks={self.chunks_dispatched} drift_wakes={self.drift_wakeups} "
            f"votes={self.votes_cast} elapsed={elapsed:.1f}s]"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "turns": self.turns,
            "frontier_prompt_tokens": self.frontier_prompt_tokens,
            "frontier_completion_tokens": self.frontier_completion_tokens,
            "frontier_total_tokens": self.frontier_total_tokens,
            "qwen_prompt_tokens": self.qwen_prompt_tokens,
            "qwen_completion_tokens": self.qwen_completion_tokens,
            "qwen_total_tokens": self.qwen_total_tokens,
            "lfm3_total_tokens": self.lfm3_total_tokens,
            "frontier_tokens_saved_pct": self.frontier_tokens_saved_pct,
            "chunks_dispatched": self.chunks_dispatched,
            "drift_wakeups": self.drift_wakeups,
            "steers_sent": self.steers_sent,
            "votes_cast": self.votes_cast,
            "witness_checks": self.witness_checks,
            "witness_failures_caught": self.witness_failures_caught,
            "elapsed_s": round(time.perf_counter() - self.started_at, 2),
        }


@dataclass
class FreeHandTurnRequest:
    session_id: str
    turn: int
    mode: str  # "orchestrate" | "drift_wakeup"
    system_prompt: str
    transcript: list[dict[str, str]]
    transcript_path: str
    workdir: str
    meter_line: str
    drift_alert: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FreeHandTurnResponse:
    ok: bool
    action: dict[str, Any]
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_text: str = ""
    error: str = ""


class FreeHandBackend(Protocol):
    provider_name: str

    def step(self, req: FreeHandTurnRequest) -> FreeHandTurnResponse:
        """Produce the next FreeHand JSON action given the current self-editable transcript."""


def _parse_action_payload(raw: Any) -> dict[str, Any]:
    """Robustly normalize FreeHand response JSON across Carbon bridge, APIs, and flexible keys."""
    if isinstance(raw, dict):
        # Unwrap nested `action_payload` or `response` if wrapped
        if "action" in raw and isinstance(raw["action"], str):
            return raw
        if raw.get("done") is True:
            return {"action": "done", "summary": str(raw.get("summary") or raw.get("advice") or "Done.")}
        if "cmd" in raw or "bash" in raw:
            return {"action": "bash", "cmd": str(raw.get("cmd") or raw.get("bash"))}
        if "guidance" in raw or "steer" in raw:
            return {"action": "steer", "guidance": str(raw.get("guidance") or raw.get("steer"))}
        if "instruction" in raw:
            return {"action": "dispatch", **raw}
        for key in ("advice", "answer", "response", "content"):
            if key in raw and isinstance(raw[key], str) and raw[key].strip():
                return _parse_action_payload(raw[key])
        return raw

    txt = str(raw or "").strip()
    if not txt:
        return {}
    # Strip markdown fences if present
    if txt.startswith("```"):
        lines = txt.splitlines()
        if len(lines) >= 2:
            txt = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return _parse_action_payload(parsed)
    except json.JSONDecodeError:
        pass
    # Find embedded JSON object
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(txt[start : end + 1])
            if isinstance(parsed, dict):
                return _parse_action_payload(parsed)
        except json.JSONDecodeError:
            pass
    # Plain-text fallback: treat as `steer` when in drift mode or `done` summary
    return {"action": "done", "summary": txt}


class CallbackFreeHandBackend:
    """In-process Python callback backend for deterministic tests & custom orchestrators."""

    provider_name = "freehand-callback"

    def __init__(self, fn: Callable[[FreeHandTurnRequest], dict[str, Any] | str], *, name: str = "antigravity-carbon-freehand"):
        self._fn = fn
        self.provider_name = name

    def step(self, req: FreeHandTurnRequest) -> FreeHandTurnResponse:
        out = self._fn(req)
        action = _parse_action_payload(out)
        raw = json.dumps(out) if isinstance(out, dict) else str(out)
        prompt_chars = len(req.system_prompt) + sum(len(m.get("content", "")) for m in req.transcript)
        return FreeHandTurnResponse(
            ok=bool(action),
            action=action,
            provider=self.provider_name,
            prompt_tokens=max(1, prompt_chars // 4),
            completion_tokens=max(1, len(raw) // 4),
            raw_text=raw,
        )


class CarbonBridgeFreeHandBackend:
    """Option A default: Antigravity Carbon file-queue bridge for live FreeHand orchestration.

    Writes `<queue_dir>/turn_<session>_<n>[_<mode>].json` and waits for
    `<queue_dir>/resp_<session>_<n>[_<mode>].json`. Accepts both structured FreeHand JSON
    (`{"action": "dispatch"|"bash"|"steer"|"abort"|"vote"|"done", ...}`) AND flexible keys
    (`advice`/`answer`/`response`/`content`). Never silently swallows malformed files.
    """

    provider_name = "antigravity-carbon-freehand"

    def __init__(
        self,
        queue_dir: Path | str = ".fh2/freehand_queue",
        *,
        poll_timeout_s: float = 240.0,
        poll_interval_s: float = 0.5,
    ):
        self.queue_dir = Path(queue_dir).resolve()
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.poll_timeout_s = float(poll_timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self.cancel_event: Any | None = None

    def step(self, req: FreeHandTurnRequest) -> FreeHandTurnResponse:
        suffix = f"_{req.mode}_{uuid.uuid4().hex[:6]}" if req.mode == "drift_wakeup" else ""
        stem = f"{req.session_id}_t{req.turn:02d}{suffix}"
        req_path = self.queue_dir / f"turn_{stem}.json"
        resp_path = self.queue_dir / f"resp_{stem}.json"
        req_path.write_text(json.dumps(req.to_dict(), indent=2) + "\n", encoding="utf-8")

        deadline = time.perf_counter() + max(0.0, self.poll_timeout_s)
        warned = False
        prompt_chars = len(req.system_prompt) + sum(len(m.get("content", "")) for m in req.transcript)
        while True:
            if resp_path.is_file():
                try:
                    raw_txt = resp_path.read_text(encoding="utf-8")
                    try:
                        data = json.loads(raw_txt)
                    except json.JSONDecodeError:
                        # fh2 v5.2: Auto-recover common invalid escapes (e.g. `\x27` or `\'`) instead of timing out 240s!
                        sanitized = raw_txt.replace("\\x27", "'").replace("\\'", "'")
                        data = json.loads(sanitized)
                    action = _parse_action_payload(data)
                    if action and action.get("action"):
                        p_tok = int(data.get("prompt_tokens") or max(1, prompt_chars // 4)) if isinstance(data, dict) else max(1, prompt_chars // 4)
                        c_tok = int(
                            (data.get("completion_tokens") or data.get("tokens_est") or max(1, len(json.dumps(action)) // 4))
                            if isinstance(data, dict)
                            else max(1, len(json.dumps(action)) // 4)
                        )
                        return FreeHandTurnResponse(
                            ok=True,
                            action=action,
                            provider=str(data.get("provider") or self.provider_name) if isinstance(data, dict) else self.provider_name,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            raw_text=json.dumps(action),
                        )
                    elif not warned:
                        print(
                            f"[WARN fh2.freehand] `{resp_path.name}` missing valid FreeHand `action` (data={str(data)[:160]})",
                            file=sys.stderr,
                            flush=True,
                        )
                        warned = True
                except json.JSONDecodeError as exc:
                    if not warned:
                        print(f"[WARN fh2.freehand] `{resp_path.name}` invalid JSON: {exc}", file=sys.stderr, flush=True)
                        warned = True
            if self.cancel_event is not None and getattr(self.cancel_event, "is_set", lambda: False)():
                return FreeHandTurnResponse(
                    ok=False,
                    action={"action": "done", "summary": "Cancelled by user"},
                    provider=self.provider_name,
                    error="Cancelled by user",
                )
            if time.perf_counter() >= deadline:
                break
            time.sleep(self.poll_interval_s)

        return FreeHandTurnResponse(
            ok=False,
            action={"action": "done", "summary": f"FreeHand turn timed out waiting on {req_path.name}"},
            provider=self.provider_name,
            error=f"timeout ({self.poll_timeout_s:.0f}s) waiting for {resp_path}",
        )


class OpenAICompatibleFreeHandBackend:
    """Drop-in API backend for Gemini / OpenAI / ClinePass OpenAI-compatible Frontier models."""

    def __init__(
        self,
        api_base: str,
        *,
        model: str,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 60.0,
        max_tokens: int = 700,
    ):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.provider_name = f"freehand-api:{model}"

    def step(self, req: FreeHandTurnRequest) -> FreeHandTurnResponse:
        messages = [{"role": "system", "content": req.system_prompt}, *req.transcript]
        if req.drift_alert:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "[PASSIVE LFM3 DRIFT ALERT]\n"
                        + json.dumps(req.drift_alert, indent=2)
                        + "\nReply ONLY with JSON: `{\"action\": \"steer\", \"guidance\": \"...\"}` "
                        "or `{\"action\": \"abort\", \"reason\": \"...\"}` (or `{\"action\": \"continue\"}`)."
                    ),
                }
            )
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": self.max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "fh2-freehand-v5/0.5.0",
        }
        if self.api_key and self.api_key != "none":
            headers["Authorization"] = f"Bearer {self.api_key}"
        http_req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with _open_url(http_req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = str((((body.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
        usage = body.get("usage") or {}
        action = _parse_action_payload(content)
        return FreeHandTurnResponse(
            ok=bool(action),
            action=action,
            provider=self.provider_name,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or max(1, len(content) // 4)),
            raw_text=content,
        )


class SoloFreeHandBackend:
    """Zero-API-Key `$0` Local Mode: runs Qwen4-35B-A3B inside Harness² + LFM3 Watchdog directly.

    Dispatches the task on Turn 1, optionally dispatches 1 automated repair chunk if verification
    fails on Turn 2, and finishes with `0` frontier tokens (`100.0%` frontier tokens saved).
    """

    provider_name = "solo-qwen4-local"

    def __init__(self, *, max_repair_chunks: int = 1):
        self.max_repair_chunks = max(0, int(max_repair_chunks))

    def step(self, req: FreeHandTurnRequest) -> FreeHandTurnResponse:
        if req.mode == "drift_wakeup":
            alert = req.drift_alert or {}
            if not alert.get("modified_files"):
                return FreeHandTurnResponse(
                    ok=True,
                    action={
                        "action": "steer",
                        "guidance": (
                            "Stop redundant reading/grepping. Apply your surgical source edit now via "
                            "`edit_file` or `write_file`, then run verification via `run_cmd`."
                        ),
                    },
                    provider=self.provider_name,
                    prompt_tokens=0,
                    completion_tokens=0,
                )
            return FreeHandTurnResponse(
                ok=True,
                action={"action": "continue"},
                provider=self.provider_name,
                prompt_tokens=0,
                completion_tokens=0,
            )

        if req.turn == 1:
            return FreeHandTurnResponse(
                ok=True,
                action={"action": "dispatch", "title": "Execute coding task (Solo Qwen4)"},
                provider=self.provider_name,
                prompt_tokens=0,
                completion_tokens=0,
            )

        last_obs = (req.transcript[-1].get("content") or "") if req.transcript else ""
        if last_obs.startswith("[ADVERSARIAL WITNESS REPRODUCED FAILURE]"):
            return FreeHandTurnResponse(
                ok=True,
                action={
                    "action": "dispatch",
                    "title": "Repair witness-reproduced edge case (Solo Qwen4)",
                    "instruction": (
                        "An independent Adversarial Witness check broke your patch in a fresh workspace copy. "
                        "Fix the exact reproduced failure below and verify both the witness command and existing tests pass.\n\n"
                        f"{last_obs[:1800]}"
                    ),
                },
                provider=self.provider_name,
                prompt_tokens=0,
                completion_tokens=0,
            )
        chunk_ok = "ok=True" in last_obs
        verified_fail = "verified=False" in last_obs
        if not chunk_ok and verified_fail and req.turn <= 1 + self.max_repair_chunks:
            return FreeHandTurnResponse(
                ok=True,
                action={
                    "action": "dispatch",
                    "title": "Repair failing verification (Solo Qwen4)",
                    "instruction": (
                        "Your previous edit failed verification. Inspect the verification failure below, "
                        "apply a surgical fix, and re-run verification until it exits 0.\n\n"
                        f"{last_obs[:1600]}"
                    ),
                },
                provider=self.provider_name,
                prompt_tokens=0,
                completion_tokens=0,
            )

        summary = (
            "Completed task in Solo Qwen4 mode (0 frontier tokens used)."
            if chunk_ok
            else "Solo Qwen4 run finished with unresolved verification or worker errors."
        )
        return FreeHandTurnResponse(
            ok=chunk_ok,
            action={"action": "done", "summary": summary},
            provider=self.provider_name,
            prompt_tokens=0,
            completion_tokens=0,
            error="" if chunk_ok else summary,
        )


@dataclass
class FreeHandRunResult:
    session_id: str
    session_dir: str
    ok: bool
    summary: str
    meter: dict[str, Any]
    chunks: list[dict[str, Any]]
    votes: list[dict[str, Any]]
    final_diff_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FreeHandOrchestrator:
    """True Microsoft FreeHand Low-Interference Frontier Orchestrator (`fh2 v5`).

    Combines:
      - Microsoft FreeHand minimal loop (single `bash` tool + self-editable `transcript.json` + meter)
      - Local `$0` `LFM3-1.7B` passive drift watchdog (keeps FreeHand asleep during healthy progress)
      - Google `Harness²` `Qwen4-35B-A3B` coding worker + 3-vote quorum self-evolution (`fh2 vote`)
    """

    def __init__(
        self,
        *,
        frontier_backend: FreeHandBackend,
        worker: QwenCodingWorker,
        system_one: SystemOneEngine,
        quorum_store: QuorumStore,
        state_dir: Path | str = ".fh2",
        max_orchestrator_turns: int = 12,
        max_drift_wakeups_per_chunk: int = 2,
        bash_runner: Callable[[str, Path, int], tuple[int, str]] | None = None,
        event_cb: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: Any | None = None,
        enable_witness: bool = False,
        witness_backend: ChatBackend | None = None,
        modulator_enabled: bool = True,
    ):
        self.frontier = frontier_backend
        self.worker = worker
        self.system_one = system_one
        self.quorum = quorum_store
        self.state_dir = Path(state_dir).resolve()
        self.max_orchestrator_turns = max_orchestrator_turns
        self.max_drift_wakeups_per_chunk = max_drift_wakeups_per_chunk
        self.bash_runner = bash_runner
        self.event_cb = event_cb
        self.cancel_event = cancel_event
        self.enable_witness = enable_witness
        self.witness_backend = witness_backend
        self.modulator_enabled = modulator_enabled

    def _run_bash(self, cmd: str, workdir: Path, timeout_s: int = 120) -> tuple[int, str]:
        if self.bash_runner is not None:
            return self.bash_runner(cmd, workdir, timeout_s)
        try:
            proc = subprocess.run(
                ["bash", "-lc", cmd],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                errors="replace",
            )
            out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
            return proc.returncode, out.strip()
        except subprocess.TimeoutExpired:
            return 124, f"TIMEOUT after {timeout_s}s"

    def _git_diff_compact(self, workdir: Path, max_chars: int = 3200) -> str:
        # Run git natively on the host when workdir exists locally (0.05s vs >20s virtiofs timeout!).
        if workdir.is_dir() and (workdir / ".git").exists():
            try:
                p_stat = subprocess.run(
                    ["git", "diff", "--stat"],
                    cwd=str(workdir),
                    capture_output=True,
                    text=True,
                    timeout=15,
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
                if p_diff.returncode == 0:
                    stat_s = (p_stat.stdout or "").strip()
                    diff_s = (p_diff.stdout or "").strip()
                    if not diff_s:
                        return ""
                    out = (f"{stat_s}\n---\n{diff_s}" if stat_s else diff_s)
                    return out[:max_chars]
            except Exception:  # noqa: BLE001
                pass
        rc, out = self._run_bash("git diff --stat && echo '---' && git diff", workdir, timeout_s=20)
        if rc != 0:
            return ""
        return out[:max_chars]

    @staticmethod
    def _compact_bash_output(out: str, max_chars: int = 1800) -> str:
        """Strip verbose pytest warnings blocks and keep head+tail so Frontier context stays lean."""
        text = out or ""
        w_idx = text.find("=============================== warnings summary ===============================")
        if w_idx != -1:
            end_idx = text.find("-- Docs:", w_idx)
            if end_idx != -1:
                nl = text.find("\n", end_idx)
                after = text[nl + 1 :] if nl != -1 else ""
                text = text[:w_idx].rstrip() + "\n[...warnings summary omitted...]\n" + after.lstrip()
        if len(text) <= max_chars:
            return text
        head = max_chars // 2
        tail = max_chars - head - 30
        return text[:head].rstrip() + "\n...[truncated]...\n" + text[-tail:].lstrip()

    def _load_transcript(self, transcript_path: Path, fallback: list[dict[str, str]]) -> list[dict[str, str]]:
        """Re-read `transcript.json` before every turn so FreeHand's self-edits take effect immediately."""
        if transcript_path.is_file():
            try:
                loaded = json.loads(transcript_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list) and all(isinstance(x, dict) and "role" in x and "content" in x for x in loaded):
                    return loaded
            except json.JSONDecodeError:
                pass
        return fallback

    def _save_transcript(self, transcript_path: Path, transcript: list[dict[str, str]]) -> None:
        transcript_path.write_text(json.dumps(transcript, indent=2) + "\n", encoding="utf-8")

    def run(
        self,
        *,
        task: str,
        workdir: Path | str,
        difficulty: str = "medium",
        category: str = "general",
        default_verify_cmd: str = "",
        chunk_max_wall_s: float | None = 540.0,
        event_cb: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: Any | None = None,
        enable_witness: bool | None = None,
    ) -> FreeHandRunResult:
        active_cb = event_cb if event_cb is not None else self.event_cb
        active_cancel = cancel_event if cancel_event is not None else self.cancel_event
        use_witness = self.enable_witness if enable_witness is None else bool(enable_witness)
        witness_ran = False
        pending_witness_repro = ""
        if hasattr(self.frontier, "cancel_event"):
            self.frontier.cancel_event = active_cancel

        wd = Path(workdir).resolve()
        session_id = f"fh5-{uuid.uuid4().hex[:8]}"
        session_dir = self.state_dir / "freehand_sessions" / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        transcript_path = session_dir / "transcript.json"

        def _emit(ev_type: str, **payload: Any) -> None:
            if active_cb is not None:
                try:
                    active_cb(
                        {
                            "source": "freehand",
                            "type": ev_type,
                            "session_id": session_id,
                            "ts": time.time(),
                            **payload,
                        }
                    )
                except Exception:  # noqa: BLE001
                    pass

        sys_prompt = FREEHAND_V5_PROMPT.replace("{transcript_path}", str(transcript_path))
        (session_dir / "prompt.md").write_text(sys_prompt + "\n", encoding="utf-8")
        (session_dir / "task.md").write_text(task + "\n", encoding="utf-8")

        meter = FreeHandMeter()
        chunks_log: list[dict[str, Any]] = []
        votes_log: list[dict[str, Any]] = []

        _emit(
            "session_start",
            task=task,
            workdir=str(wd),
            difficulty=difficulty,
            category=category,
            verify_cmd=default_verify_cmd,
            provider=self.frontier.provider_name,
            session_dir=str(session_dir),
            meter=meter.to_dict(),
        )

        # Compact initial workspace snapshot (zero full file dumps)
        _, ls_out = self._run_bash("ls -la | head -n 30", wd, timeout_s=15)
        transcript: list[dict[str, str]] = [
            {
                "role": "user",
                "content": (
                    f"# Task ({difficulty}/{category})\n{task.strip()}\n\n"
                    f"# Workspace (`{wd}`)\n```\n{ls_out[:1200]}\n```\n"
                    + (f"# Default Verification Command\n`{default_verify_cmd}`\n" if default_verify_cmd else "")
                    + "\nStart by inspecting only what you need (or dispatching directly to Qwen4). "
                    "Remember to keep your own context compact in `transcript.json`."
                ),
            }
        ]
        self._save_transcript(transcript_path, transcript)

        final_summary = ""
        done_ok = False

        for turn in range(1, self.max_orchestrator_turns + 1):
            if active_cancel is not None and getattr(active_cancel, "is_set", lambda: False)():
                final_summary = "Cancelled by user."
                done_ok = False
                _emit("session_cancelled", turn=turn, meter=meter.to_dict())
                break
            # Genuine FreeHand: re-read editable transcript.json before every turn!
            transcript = self._load_transcript(transcript_path, transcript)
            meter.turns = turn
            ctx_chars = len(sys_prompt) + sum(len(m.get("content", "")) for m in transcript)

            _emit("frontier_thinking", turn=turn, mode="orchestrate", meter=meter.to_dict())
            req = FreeHandTurnRequest(
                session_id=session_id,
                turn=turn,
                mode="orchestrate",
                system_prompt=sys_prompt,
                transcript=transcript,
                transcript_path=str(transcript_path),
                workdir=str(wd),
                meter_line=meter.format_line(ctx_chars),
            )
            resp = self.frontier.step(req)
            meter.frontier_prompt_tokens += resp.prompt_tokens
            meter.frontier_completion_tokens += resp.completion_tokens

            action = resp.action or {}
            act_name = str(action.get("action") or "done").strip().lower()
            transcript.append({"role": "assistant", "content": json.dumps(action)})
            _emit(
                "frontier_action",
                turn=turn,
                action=act_name,
                payload=action,
                provider=resp.provider,
                ok=resp.ok,
                error=resp.error,
                meter=meter.to_dict(),
            )

            if not resp.ok or act_name == "done":
                final_summary = str(action.get("summary") or resp.error or "FreeHand orchestrator finished.")
                done_ok = bool(resp.ok)

                # If a witness repro command was caught earlier, replay it in a fresh copy before accepting done!
                if done_ok and pending_witness_repro:
                    w_rc, w_out = replay_witness_probe(wd, pending_witness_repro)
                    _emit(
                        "witness_replay",
                        repro_cmd=pending_witness_repro,
                        exit_code=w_rc,
                        passed=(w_rc == 0),
                    )
                    if w_rc != 0:
                        done_ok = False
                        final_summary = f"Witness reproduction command still failed (rc={w_rc}): {w_out[:400]}"
                    pending_witness_repro = ""

                # PathGuided Modulator Adversarial Witness Check (runs once on finished builds in a disposable copy)
                if done_ok and use_witness and not witness_ran and turn < self.max_orchestrator_turns:
                    witness_ran = True
                    meter.witness_checks += 1
                    wres = run_witness_check(
                        workdir=wd,
                        task=task,
                        witness_backend=self.witness_backend or self.worker.backend,
                        builder_summary=final_summary,
                        verify_cmd=default_verify_cmd,
                        allow_clean_tree=not (wd / ".git").exists(),
                        event_cb=active_cb,
                    )
                    meter.qwen_prompt_tokens += wres.prompt_tokens
                    meter.qwen_completion_tokens += wres.completion_tokens
                    if wres.reproduced_failure:
                        meter.witness_failures_caught += 1
                        pending_witness_repro = wres.repro_cmd
                        w_obs = (
                            f"[ADVERSARIAL WITNESS REPRODUCED FAILURE]\n"
                            f"Repro Command: `{wres.repro_cmd}` (fresh-copy exit_code={wres.replay_exit_code})\n"
                            f"Rationale: {wres.rationale}\n"
                            f"Failure Output:\n{wres.replay_output[:1000]}\n"
                            f"{meter.format_line(ctx_chars)}\n"
                            "Dispatch a surgical repair chunk to fix this reproduced edge-case failure, then finish with `done`."
                        )
                        transcript.append({"role": "user", "content": w_obs})
                        self._save_transcript(transcript_path, transcript)
                        continue

                self._save_transcript(transcript_path, transcript)
                break

            if act_name == "bash":
                cmd = str(action.get("cmd") or "").strip()
                # Save assistant turn before bash so FreeHand's bash command sees up-to-date transcript.json
                self._save_transcript(transcript_path, transcript)
                rc, out = self._run_bash(cmd, wd, timeout_s=120)
                # Re-read transcript.json in case FreeHand compacted/edited it inside bash!
                transcript = self._load_transcript(transcript_path, transcript)
                compact_out = self._compact_bash_output(out, max_chars=1800)
                _emit(
                    "bash_result",
                    turn=turn,
                    cmd=cmd,
                    exit_code=rc,
                    output=compact_out[:800],
                    meter=meter.to_dict(),
                )
                obs = f"[bash exit={rc}]\n{compact_out}\n{meter.format_line(ctx_chars)}"
                transcript.append({"role": "user", "content": obs})

            elif act_name == "vote":
                comp = str(action.get("component") or "guardrails")
                feat = str(action.get("feature") or f"fh5_feature_{turn}")
                prop = str(action.get("proposal") or "")
                cid = str(action.get("chunk_id") or (chunks_log[-1]["chunk_id"] if chunks_log else ""))
                outcome = self.quorum.cast_vote(
                    component=comp,
                    feature=feat,
                    proposal=prop,
                    chunk_id=cid,
                    voter_model=self.frontier.provider_name,
                    auto_evolve=False,
                )
                meter.votes_cast += 1
                votes_log.append(outcome.to_dict())
                _emit("vote_cast", turn=turn, outcome=outcome.to_dict(), meter=meter.to_dict())
                obs = f"[fh2 vote recorded]\n{json.dumps(outcome.to_dict(), indent=2)}\n{meter.format_line(ctx_chars)}"
                transcript.append({"role": "user", "content": obs})

            elif act_name == "dispatch":
                title = str(action.get("title") or f"Chunk {meter.chunks_dispatched + 1}")
                instr = str(action.get("instruction") or task)
                files = list(action.get("files") or [])
                verify = str(action.get("verify") or default_verify_cmd)
                prof = route_task(instr, difficulty=difficulty, category=category)
                c_max_turns = int(action.get("max_turns") or prof.max_turns_chunk1)
                chunk_id = f"{session_id}-c{meter.chunks_dispatched + 1}"

                # Passive Local LFM3-1.7B Watchdog ($0): wakes FreeHand ONLY on genuine drift!
                chunk_wakes = {"count": 0}
                s1_before = self.system_one.snapshot_usage()

                def _drift_watchdog(snap: dict[str, Any]) -> dict[str, Any] | None:
                    if chunk_wakes["count"] >= self.max_drift_wakeups_per_chunk:
                        return None
                    diff_snip = self._git_diff_compact(wd, max_chars=1400)
                    wdec = self.system_one.decide_drift_watchdog(
                        problem_digest=task[:700],
                        plan_summary=instr[:600],
                        recent_actions=snap.get("recent_actions") or [],
                        modified_files=snap.get("modified_files") or [],
                        diff_summary=diff_snip[:800],
                        recent_errors=len(snap.get("recent_errors") or []),
                        turn=int(snap.get("turn") or 0),
                        max_turns=int(snap.get("max_turns") or c_max_turns),
                        repeated_loop=bool(snap.get("repeated_loop")),
                        tests_green=bool(snap.get("tests_green")),
                    )
                    _emit(
                        "watchdog_check",
                        chunk_id=chunk_id,
                        worker_turn=int(snap.get("turn") or 0),
                        choice=wdec.choice,
                        confidence=round(wdec.confidence, 2),
                        rationale=wdec.rationale[:200],
                    )
                    if (
                        wdec.choice == "ready_for_signoff"
                        and (snap.get("modified_files") or [])
                        and bool(snap.get("tests_green"))
                    ):
                        return {
                            "action": "wrap_up",
                            "guidance": "Local watchdog confirmed edits are in place and tests are green. Return your concise final summary now without extra tool calls.",
                        }
                    if wdec.choice != "wake_freehand_drift":
                        return None

                    # fh2 v5.2 Watchdog Precision Gate:
                    # 1. Never wake Frontier right after Qwen4 edited a file with 0 errors and no loop — let it run verify first!
                    # 2. Suppress low-confidence (<0.80) periodic wakeups when there are 0 errors and no repeated loop.
                    mods_now = snap.get("modified_files") or []
                    errs_now = snap.get("recent_errors") or []
                    is_loop = bool(snap.get("repeated_loop"))
                    is_dirty_post_edit = bool(mods_now) and bool(snap.get("dirty_since_last_cmd"))
                    turn_now = int(snap.get("turn") or 0)
                    if not errs_now and not is_loop:
                        if is_dirty_post_edit and turn_now < max(6, c_max_turns - 2):
                            return None
                        if wdec.confidence < 0.80:
                            return None

                    # Genuine drift detected by local LFM3 -> wake FreeHand with compact <=500-tok alert!
                    chunk_wakes["count"] += 1
                    meter.drift_wakeups += 1
                    alert = {
                        "chunk_id": chunk_id,
                        "turn": f"{snap['turn']}/{snap['max_turns']}",
                        "lfm3_confidence": round(wdec.confidence, 2),
                        "lfm3_rationale": wdec.rationale,
                        "modified_files": mods_now,
                        "recent_actions": (snap.get("recent_actions") or [])[-4:],
                        "recent_errors": [e[:200] for e in errs_now[-2:]],
                        "git_diff_head": diff_snip[:1000],
                    }
                    compact_wake_tr = [
                        {
                            "role": "user",
                            "content": (
                                f"[COMPACT DRIFT CONTEXT]\nTask: {task[:450]}\n"
                                f"Dispatched Chunk `{title}`: {instr[:450]}"
                            ),
                        }
                    ]
                    wake_req = FreeHandTurnRequest(
                        session_id=session_id,
                        turn=turn,
                        mode="drift_wakeup",
                        system_prompt=sys_prompt,
                        transcript=compact_wake_tr,  # fh2 v5.2: ~500-tok stateless digest instead of 3.5k-tok transcript!
                        transcript_path=str(transcript_path),
                        workdir=str(wd),
                        meter_line=meter.format_line(ctx_chars),
                        drift_alert=alert,
                    )
                    _emit("drift_wakeup", chunk_id=chunk_id, alert=alert, meter=meter.to_dict())
                    wresp = self.frontier.step(wake_req)
                    meter.frontier_prompt_tokens += wresp.prompt_tokens
                    meter.frontier_completion_tokens += wresp.completion_tokens
                    _emit(
                        "drift_decision",
                        chunk_id=chunk_id,
                        ok=wresp.ok,
                        decision=wresp.action,
                        meter=meter.to_dict(),
                    )
                    if not wresp.ok:
                        return None
                    wact = wresp.action or {}
                    wa = str(wact.get("action") or "").lower()
                    if wa == "steer" and wact.get("guidance"):
                        meter.steers_sent += 1
                        return {"action": "steer", "guidance": str(wact["guidance"])}
                    if wa == "abort":
                        return {"action": "abort", "reason": str(wact.get("reason") or "FreeHand aborted drifting chunk")}
                    return None

                chunk = CodingChunk(
                    chunk_id=chunk_id,
                    title=title,
                    instruction=instr,
                    workdir=str(wd),
                    target_files=files,
                    verify_cmd=verify,
                    max_turns=c_max_turns,
                    reasoning_effort=prof.reasoning_effort,
                    max_tokens=prof.max_tokens,
                    max_wall_s=chunk_max_wall_s,
                    reasoning_schedule=prof.reasoning_schedule,
                    gen_high_turns=prof.gen_high_turns,
                    fix_high_turns=prof.fix_high_turns,
                    min_reasoning_effort=prof.min_reasoning_effort,
                    system_one=self.system_one,
                    auto_consult_on_stall=False,  # FreeHand + LFM3 Watchdog owns steering!
                    cmd_runner=self.bash_runner,
                    drift_watchdog_cb=_drift_watchdog,
                    event_cb=active_cb,
                    cancel_event=active_cancel,
                    modulator_enabled=self.modulator_enabled,
                )
                self.quorum.archive_chunk(chunk, wd)
                meter.chunks_dispatched += 1
                cres = self.worker.execute_chunk(chunk)

                s1_after = self.system_one.snapshot_usage()
                meter.lfm3_total_tokens += max(0, s1_after["total_tokens"] - s1_before["total_tokens"])
                meter.qwen_prompt_tokens += cres.prompt_tokens
                meter.qwen_completion_tokens += cres.completion_tokens

                diff_after = self._git_diff_compact(wd, max_chars=2600)
                chunks_log.append(
                    {
                        "chunk_id": chunk_id,
                        "title": title,
                        "ok": cres.ok,
                        "verified": cres.verified,
                        "turns": cres.turns,
                        "modified_files": cres.modified_files,
                        "qwen_tokens": cres.prompt_tokens + cres.completion_tokens,
                        "drift_wakeups": chunk_wakes["count"],
                        "summary": cres.summary[:500],
                    }
                )
                obs = (
                    f"[Qwen4 Chunk `{chunk_id}` finished: ok={cres.ok} verified={cres.verified} "
                    f"turns={cres.turns}/{c_max_turns} modified={cres.modified_files}]\n"
                    f"Worker Summary:\n{cres.summary[:700]}\n\n"
                    + (f"Verify Output (rc={cres.verify_exit_code}):\n{cres.verify_output[-800:]}\n\n" if cres.verify_output else "")
                    + f"Current `git diff` ({len(diff_after)} chars):\n```diff\n{diff_after}\n```\n"
                    + f"{meter.format_line(ctx_chars)}\n"
                    "Inspect/verify with `bash`, dispatch a surgical fix chunk if needed, cast `vote` if Harness² caused friction, or finish with `done`."
                )
                transcript.append({"role": "user", "content": obs})
            else:
                transcript.append(
                    {
                        "role": "user",
                        "content": (
                            f"[ERROR] Unknown action `{act_name}`. Use one of: bash, dispatch, steer, abort, vote, done.\n"
                            f"{meter.format_line(ctx_chars)}"
                        ),
                    }
                )

            self._save_transcript(transcript_path, transcript)

        final_diff = self._git_diff_compact(wd, max_chars=200_000)
        res = FreeHandRunResult(
            session_id=session_id,
            session_dir=str(session_dir),
            ok=done_ok,
            summary=final_summary,
            meter=meter.to_dict(),
            chunks=chunks_log,
            votes=votes_log,
            final_diff_bytes=len(final_diff),
        )
        (session_dir / "result.json").write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
        _emit("session_done", result=res.to_dict(), meter=meter.to_dict())
        return res

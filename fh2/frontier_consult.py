"""fh2 v4.2 Gated `consult_frontier` Engine: Mid-Task Frontier Escalation + LFM3 Gatekeeper.

Allows `Qwen4-35B-A3B` (`3B` active) to request a surgical, token-lean hint (~400 output tokens)
from a Frontier Architect (Antigravity Carbon via file-queue bridge, or any live OpenAI/Gemini/
Anthropic/ClinePass endpoint) ONLY when genuinely stuck — preventing lazy Turn-1 offloading via:
  1. Per-tier hard cap (`fast_exec=0`, `structured_eng=1`, `deep_algo=2`).
  2. Local `LFM3-1.7B` System-1 `[consult_gate]` single-forward-pass check (`allow_consult` vs
     `try_locally_first`) verifying the worker inspected files / attempted a local approach first.
  3. Exact 3-tier token accounting (`frontier_consults`, `frontier_prompt_tokens`,
     `frontier_completion_tokens`) so frontier token savings remain verifiable.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from .tunnel import _open_url


@dataclass(frozen=True)
class ConsultRequest:
    request_id: str
    chunk_id: str
    question: str
    error_or_snippet: str
    tried_so_far: str
    workdir: str
    turn: int
    max_tokens: int = 450

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConsultResponse:
    ok: bool
    advice: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    blocked_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FrontierConsultant(Protocol):
    provider_name: str

    def consult(self, req: ConsultRequest) -> ConsultResponse:
        """Return a concise, surgical frontier hint for a stuck coding worker."""


class CallbackFrontierConsultant:
    """In-process Python callback consultant (great for orchestrators and deterministic tests)."""

    provider_name = "antigravity-carbon-callback"

    def __init__(self, fn: Callable[[ConsultRequest], str | ConsultResponse], *, name: str = "antigravity-carbon"):
        self._fn = fn
        self.provider_name = name

    def consult(self, req: ConsultRequest) -> ConsultResponse:
        t0 = time.perf_counter()
        out = self._fn(req)
        ms = round((time.perf_counter() - t0) * 1000, 2)
        if isinstance(out, ConsultResponse):
            return out
        txt = str(out or "").strip()
        # Estimate tokens cleanly if callback returned plain text
        est_in = max(1, (len(req.question) + len(req.error_or_snippet) + len(req.tried_so_far)) // 4)
        est_out = max(1, len(txt) // 4)
        return ConsultResponse(
            ok=bool(txt),
            advice=txt,
            provider=self.provider_name,
            prompt_tokens=est_in,
            completion_tokens=est_out,
            latency_ms=ms,
        )


class CarbonFileBridgeConsultant:
    """Antigravity Carbon file-queue bridge (zero external API keys required).

    Writes a compact JSON consult ticket to `<queue_dir>/req_<id>.json` and waits up to
    `poll_timeout_s` for Antigravity Carbon to write `<queue_dir>/resp_<id>.json` containing
    `{"advice": "...", "prompt_tokens": ..., "completion_tokens": ...}`.
    If `poll_timeout_s == 0`, immediately queues the ticket for async batch Carbon review.
    """

    provider_name = "antigravity-carbon-bridge"

    def __init__(
        self,
        queue_dir: Path | str = ".fh2/consult_queue",
        *,
        poll_timeout_s: float = 90.0,
        poll_interval_s: float = 0.5,
    ):
        self.queue_dir = Path(queue_dir).resolve()
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.poll_timeout_s = float(poll_timeout_s)
        self.poll_interval_s = float(poll_interval_s)

    def consult(self, req: ConsultRequest) -> ConsultResponse:
        t0 = time.perf_counter()
        req_path = self.queue_dir / f"req_{req.request_id}.json"
        resp_path = self.queue_dir / f"resp_{req.request_id}.json"
        req_path.write_text(json.dumps(req.to_dict(), indent=2) + "\n", encoding="utf-8")

        deadline = time.perf_counter() + max(0.0, self.poll_timeout_s)
        warned_bad_schema = False
        while True:
            if resp_path.is_file():
                try:
                    data = json.loads(resp_path.read_text(encoding="utf-8"))
                    if not isinstance(data, dict):
                        data = {}
                    # Accept flexible response keys (`advice` canonical, plus `answer`/`response`/`content`)
                    # so manual or post-compaction Carbon responses are NEVER silently dropped.
                    advice = str(
                        data.get("advice")
                        or data.get("answer")
                        or data.get("response")
                        or data.get("content")
                        or ""
                    ).strip()
                    if advice:
                        est_prompt = max(
                            1,
                            (len(req.question) + len(req.error_or_snippet) + len(req.tried_so_far)) // 4,
                        )
                        comp_tok = int(
                            data.get("completion_tokens")
                            or data.get("tokens_est")
                            or max(1, len(advice) // 4)
                        )
                        prompt_tok = int(data.get("prompt_tokens") or est_prompt)
                        return ConsultResponse(
                            ok=True,
                            advice=advice,
                            provider=str(data.get("provider") or self.provider_name),
                            prompt_tokens=prompt_tok,
                            completion_tokens=comp_tok,
                            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                        )
                    elif not warned_bad_schema:
                        import sys as _sys

                        print(
                            f"[WARN fh2.frontier_consult] `{resp_path.name}` exists but has no non-empty "
                            f"`advice`/`answer`/`response`/`content` key (keys={list(data.keys())})!",
                            file=_sys.stderr,
                            flush=True,
                        )
                        warned_bad_schema = True
                except json.JSONDecodeError as exc:
                    if not warned_bad_schema:
                        import sys as _sys

                        print(
                            f"[WARN fh2.frontier_consult] `{resp_path.name}` malformed JSON: {exc}",
                            file=_sys.stderr,
                            flush=True,
                        )
                        warned_bad_schema = True
            if time.perf_counter() >= deadline:
                break
            time.sleep(self.poll_interval_s)

        return ConsultResponse(
            ok=False,
            advice="",
            provider=self.provider_name,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            blocked_reason=(
                f"Consult ticket queued at `{req_path}` (no live Carbon response within "
                f"{self.poll_timeout_s:.0f}s); continue locally or try an alternative approach."
            ),
        )


class OpenAICompatibleFrontierConsultant:
    """Calls any OpenAI-compatible Frontier endpoint (OpenAI, Gemini OpenAI compat, ClinePass, etc.)."""

    def __init__(
        self,
        api_base: str,
        *,
        model: str,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 45.0,
    ):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
        self.timeout_s = timeout_s
        self.provider_name = f"frontier:{model}"

    def consult(self, req: ConsultRequest) -> ConsultResponse:
        t0 = time.perf_counter()
        sys_msg = (
            "You are a concise Frontier Software Architect advising a fast local coding worker (Qwen4-35B-A3B). "
            "Give ONLY a surgical, actionable fix or algorithm hint in <= 250 words. "
            "No filler, no long boilerplate — pinpoint the exact root cause, math/protocol rule, or code pattern."
        )
        user_msg = (
            f"Question:\n{req.question[:1200]}\n\n"
            f"Error / Relevant Snippet:\n{req.error_or_snippet[:2000]}\n\n"
            f"Already Tried:\n{req.tried_so_far[:800]}"
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.1,
            "max_tokens": int(req.max_tokens),
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "fh2-frontier-consult/0.4.2",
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
        advice = str((((body.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
        usage = body.get("usage") or {}
        return ConsultResponse(
            ok=bool(advice),
            advice=advice,
            provider=self.provider_name,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )


def gate_frontier_consult(
    *,
    system_one: Any | None,
    question: str,
    tried_so_far: str,
    turn: int,
    tool_calls_so_far: int,
    consults_used: int,
    max_consults: int,
) -> tuple[bool, str]:
    """Enforce per-tier budget + anti-lazy-offloading gate (deterministic + LFM3 System-1)."""
    if max_consults <= 0:
        return False, "consult_frontier is disabled for this task tier (solve locally)."
    if consults_used >= max_consults:
        return False, f"consult_frontier budget exhausted ({consults_used}/{max_consults} used)."
    if turn <= 1 and tool_calls_so_far <= 1:
        return (
            False,
            "Blocked lazy Turn-1 consult: inspect workspace files and attempt a local implementation/test first.",
        )
    if len(question.strip()) < 15:
        return False, "Question too vague; include the exact bug, error message, or algorithmic question."

    if system_one is not None and hasattr(system_one, "decide"):
        state = (
            f"turn={turn}, prior_tool_calls={tool_calls_so_far}, consults_used={consults_used}/{max_consults}\n"
            f"worker_question: {question[:600]}\n"
            f"tried_so_far: {tried_so_far[:600]}"
        )
        try:
            dec = system_one.decide(
                state=state,
                question=(
                    "Should the local coding worker be allowed to consult the expensive Frontier Architect?\n"
                    "- allow_consult: worker already inspected/tried locally and hit a genuine hard blocker.\n"
                    "- try_locally_first: trivial question or worker has not tried basic local inspection yet."
                ),
                options=["allow_consult", "try_locally_first"],
            )
            if dec.choice == "try_locally_first" and not dec.deferred and dec.confidence >= 0.78:
                return False, f"System-1 [consult_gate] rejected ({dec.confidence:.2f}): try locally first."
        except Exception:  # noqa: BLE001
            pass

    return True, ""


def make_consult_request(
    *,
    chunk_id: str,
    question: str,
    error_or_snippet: str,
    tried_so_far: str,
    workdir: str,
    turn: int,
    max_tokens: int = 450,
) -> ConsultRequest:
    return ConsultRequest(
        request_id=uuid.uuid4().hex[:10],
        chunk_id=chunk_id,
        question=question.strip(),
        error_or_snippet=error_or_snippet.strip(),
        tried_so_far=tried_so_far.strip(),
        workdir=workdir,
        turn=turn,
        max_tokens=max_tokens,
    )

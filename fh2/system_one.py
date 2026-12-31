"""fh2 v4 System-1 Decision & Clairic-Style Extraction Engine.

Combines three complementary architectures for sub-100ms local agent harness control:
  1. **Jev-style Single-Forward-Pass Decision Model** (`SinglePassLogprobBackend` & `JevSystemOneBackend`):
     Runs ONE forward pass (`max_tokens=1, logprobs=True, top_logprobs=20`) over an LFM3-1.7B / LFM2
     local `llama-server` (or a native `/v1/systemone` endpoint), reading exact option token logits
     (`A/B/C/...` or `Y/N`) to compute calibrated softmax probabilities, confidence, and deferral
     (`confidence < threshold`) with zero autoregressive decoding and zero JSON parse failures.
  2. **Cloudflare Clairic-style `p_null`-Gated Typed Extraction**:
     Before extracting any structured field, runs a single-forward-pass presence probe to compute
     `p_null = P(field is absent)`. When `p_null >= null_threshold`, the extractor abstains cleanly
     (`value=None`) instead of hallucinating; only present fields run an isolated tiny-slot decode.
  3. **Andorra-One / Jev Harness Micro-Decisions & Error-State SFT Exporter**:
     Provides `[routing]`, `[verification]`, `[recovery]`, and `[bounds]` harness decisions plus a
     zero-leakage exporter that converts real `benchmarks/` trajectories into JSONL training data
     for `LiquidAI/LFM3-1.7B` LoRA fine-tuning.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .router import TaskProfile, route_task
from .tunnel import _open_url

OPTION_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True)
class DecisionResult:
    choice: str
    probabilities: dict[str, float]
    confidence: float
    deferred: bool
    latency_ms: float
    backend: str
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExtractionField:
    name: str
    field_type: str  # "text" | "path" | "number" | "boolean" | "list"
    value: Any       # None when abstained (p_null >= null_threshold)
    p_null: float
    confidence: float
    guess: Any = None
    latency_ms: float = 0.0
    backend: str = ""

    @property
    def abstained(self) -> bool:
        return self.value is None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoutingDecision:
    tier: str
    reasoning_effort: str
    max_turns: int
    max_tokens: int
    reasoning_schedule: dict[int, tuple[str, int]] | None
    allowed_tools: list[str]
    recommended_graph: str
    decision: DecisionResult
    gen_high_turns: int = 0
    fix_high_turns: int = 0
    min_reasoning_effort: str = "off"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


class SystemOneBackend(Protocol):
    name: str

    def decide_options(
        self,
        *,
        state: str,
        question: str,
        options: list[str],
        threshold: float = 0.72,
    ) -> DecisionResult:
        """Select one option with calibrated probabilities in a single forward pass."""

    def probe_presence(
        self,
        *,
        state: str,
        field_name: str,
        field_type: str,
    ) -> tuple[float, float]:
        """Return `(p_null, latency_ms)` for whether `field_name` is absent from `state`."""

    def extract_slot(
        self,
        *,
        state: str,
        field_name: str,
        field_type: str,
    ) -> tuple[Any, float]:
        """Extract a single typed field value assuming presence was already verified."""


def _softmax_logits(logits: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    """Numerically stable softmax over a mapping of option -> log-probability."""
    if not logits:
        return {}
    t = max(1e-4, float(temperature))
    max_v = max(logits.values())
    exps = {k: math.exp((v - max_v) / t) for k, v in logits.items()}
    total = sum(exps.values()) or 1.0
    return {k: round(v / total, 6) for k, v in exps.items()}


def _coerce_typed_value(raw: str, field_type: str) -> Any:
    """Coerce raw slot string into Clairic field type (`text | path | number | boolean | list`)."""
    txt = (raw or "").strip().strip("`\"'")
    if not txt or txt.lower() in ("null", "none", "n/a", "unknown", "absent"):
        return None
    ft = (field_type or "text").strip().lower()
    if ft == "boolean":
        low = txt.lower()
        if low in ("true", "yes", "y", "1"):
            return True
        if low in ("false", "no", "n", "0"):
            return False
        return None
    if ft == "number":
        m = re.search(r"-?\d+(?:\.\d+)?", txt)
        if not m:
            return None
        val_s = m.group(0)
        return float(val_s) if "." in val_s else int(val_s)
    if ft == "list":
        if txt.startswith("["):
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        parts = [p.strip().strip("`\"'") for p in re.split(r"[,;\n]+", txt) if p.strip()]
        return parts or None
    if ft == "path":
        m = re.search(r"([A-Za-z0-9_./\-]+\.[A-Za-z0-9]{1,8}|/[A-Za-z0-9_./\-]+)", txt)
        return m.group(1).rstrip(".,;:)'\"`") if m else txt
    return txt


def _extract_top_logprobs_from_openai(resp: dict[str, Any]) -> dict[str, float]:
    """Normalize `top_logprobs` from either `/v1/completions` or `/v1/chat/completions` responses."""
    choices = resp.get("choices") or []
    if not choices:
        return {}
    c0 = choices[0] or {}
    lp_obj = c0.get("logprobs") or {}

    # 1. `/v1/completions` shape: {"top_logprobs": [{"A": -0.1, "B": -2.3}]}
    top_list = lp_obj.get("top_logprobs")
    if isinstance(top_list, list) and top_list and isinstance(top_list[0], dict):
        return {str(k): float(v) for k, v in top_list[0].items() if v is not None}

    # 2. `/v1/chat/completions` shape: {"content": [{"token": "A", "top_logprobs": [{"token": "A", "logprob": -0.1}, ...]}]}
    content_lp = lp_obj.get("content")
    if isinstance(content_lp, list) and content_lp:
        first_tok = content_lp[0] or {}
        out: dict[str, float] = {}
        if first_tok.get("token") is not None and first_tok.get("logprob") is not None:
            out[str(first_tok["token"])] = float(first_tok["logprob"])
        for entry in first_tok.get("top_logprobs") or []:
            if isinstance(entry, dict) and entry.get("token") is not None and entry.get("logprob") is not None:
                out[str(entry["token"])] = float(entry["logprob"])
        if out:
            return out

    # 3. Fallback: if server omitted logprobs, read emitted text token directly with default logprob
    emitted = ""
    if isinstance(c0.get("text"), str):
        emitted = c0["text"].strip()
    elif isinstance((c0.get("message") or {}).get("content"), str):
        emitted = c0["message"]["content"].strip()
    if emitted:
        return {emitted[:1].upper(): 0.0}
    return {}


class SinglePassLogprobBackend:
    """Jev-style Single-Forward-Pass Decision + Clairic-style Extraction over `llama-server` (LFM3-1.7B).

    Reads single-token option logits (`max_tokens=1, logprobs=20`) directly from the first forward pass
    with zero autoregressive generation overhead.
    """

    name = "lfm3-single-pass"

    def __init__(
        self,
        api_base: str = "http://127.0.0.1:18081/v1",
        *,
        model: str = "lfm3-1.7b",
        api_key: str = "none",
        timeout: float = 35.0,
        temperature: float = 1.0,
        use_chat_endpoint: bool = True,
    ):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.use_chat_endpoint = use_chat_endpoint
        self.usage_calls: int = 0
        self.usage_prompt_tokens: int = 0
        self.usage_completion_tokens: int = 0

    def snapshot_usage(self) -> dict[str, int]:
        return {
            "calls": self.usage_calls,
            "prompt_tokens": self.usage_prompt_tokens,
            "completion_tokens": self.usage_completion_tokens,
            "total_tokens": self.usage_prompt_tokens + self.usage_completion_tokens,
        }

    def _record_usage(self, resp: dict[str, Any]) -> None:
        self.usage_calls += 1
        u = resp.get("usage") or {}
        pt = int(u.get("prompt_tokens") or 0)
        ct = int(u.get("completion_tokens") or 0)
        if pt == 0 and isinstance(resp.get("timings"), dict):
            t = resp["timings"]
            pt = int(t.get("prompt_n") or 0) + int(t.get("cache_n") or 0)
            ct = int(t.get("predicted_n") or 0)
        self.usage_prompt_tokens += pt
        self.usage_completion_tokens += ct

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "fh2-system1/0.4",
        }
        if self.api_key and self.api_key != "none":
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.api_base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with _open_url(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        self._record_usage(body)
        return body

    def _render_chatml_no_think(self, messages: list[dict[str, str]]) -> str:
        """Render ChatML with an empty `<think>\\n</think>\\n` assistant prefill so LFM3/Qwen3/4
        reasoning models emit calibrated System-1 logits & clean slots without thinking chatter."""
        parts: list[str] = []
        for m in messages:
            role = m["role"]
            content = m["content"]
            if role == "assistant":
                parts.append(f"<|im_start|>assistant\n<think>\n</think>\n{content}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n<think>\n</think>\n")
        return "".join(parts)

    def _single_token_logprobs(
        self,
        prompt: str,
        *,
        chat_messages: list[dict[str, str]] | None = None,
    ) -> tuple[dict[str, float], float]:
        t0 = time.perf_counter()
        msgs = chat_messages or [
            {
                "role": "system",
                "content": "You are a calibrated System-1 decision classifier. Respond with ONLY a single uppercase option letter.",
            },
            {"role": "user", "content": prompt},
        ]
        if self.use_chat_endpoint:
            # Prefer `/completions` with ChatML empty-think prefill on llama-server (bypasses CoT),
            # falling back to `/chat/completions` if a server only exposes the chat endpoint.
            try:
                resp = self._post_json(
                    "/completions",
                    {
                        "model": self.model,
                        "prompt": self._render_chatml_no_think(msgs),
                        "max_tokens": 1,
                        "temperature": 0.0,
                        "logprobs": 20,
                        "cache_prompt": True,
                    },
                )
                return _extract_top_logprobs_from_openai(resp), round((time.perf_counter() - t0) * 1000, 2)
            except urllib.error.HTTPError as exc:
                if exc.code not in (404, 405):
                    raise
            resp = self._post_json(
                "/chat/completions",
                {
                    "model": self.model,
                    "messages": msgs,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": True,
                    "top_logprobs": 20,
                    "reasoning_effort": "off",
                    "chat_template_kwargs": {"enable_thinking": False},
                    "cache_prompt": True,
                },
            )
            return _extract_top_logprobs_from_openai(resp), round((time.perf_counter() - t0) * 1000, 2)

        resp = self._post_json(
            "/completions",
            {
                "model": self.model,
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": 20,
                "cache_prompt": True,
            },
        )
        return _extract_top_logprobs_from_openai(resp), round((time.perf_counter() - t0) * 1000, 2)

    def _score_labels(
        self,
        raw_top_lp: dict[str, float],
        label_to_option: dict[str, str],
    ) -> dict[str, float]:
        """Map raw token logprobs (handling leading spaces & case) onto the candidate option labels."""
        best_lp: dict[str, float] = {}
        min_seen = min(raw_top_lp.values()) if raw_top_lp else -12.0
        floor_lp = min(min_seen - 4.0, -15.0)

        for tok, lp in raw_top_lp.items():
            norm = tok.strip().upper()
            if norm in label_to_option:
                prev = best_lp.get(norm)
                if prev is None or lp > prev:
                    best_lp[norm] = lp

        option_logits = {
            opt: best_lp.get(lbl, floor_lp)
            for lbl, opt in label_to_option.items()
        }
        return _softmax_logits(option_logits, temperature=self.temperature)

    def decide_options(
        self,
        *,
        state: str,
        question: str,
        options: list[str],
        threshold: float = 0.72,
    ) -> DecisionResult:
        if not options:
            raise ValueError("options must be non-empty")
        if len(options) > len(OPTION_LABELS):
            raise ValueError(f"At most {len(OPTION_LABELS)} options supported")

        label_to_option = {OPTION_LABELS[i]: opt for i, opt in enumerate(options)}
        opt_lines = "\n".join(f"{lbl}) {opt}" for lbl, opt in label_to_option.items())
        prompt = (
            f"[STATE]\n{state[:6000].strip()}\n\n"
            f"[DECISION]\n{question.strip()}\n"
            f"{opt_lines}\n"
            f"Respond with ONLY the single letter ({'/'.join(label_to_option)}).\n"
            f"Answer:"
        )
        chat_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a calibrated System-1 classifier. Output ONLY a single uppercase option letter "
                    f"({', '.join(label_to_option)}) with no extra text or explanation."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        raw_lp, latency_ms = self._single_token_logprobs(prompt, chat_messages=chat_msgs)
        probs = self._score_labels(raw_lp, label_to_option)
        choice = max(probs, key=lambda k: probs[k])
        conf = float(probs[choice])
        return DecisionResult(
            choice=choice,
            probabilities=probs,
            confidence=round(conf, 4),
            deferred=conf < threshold,
            latency_ms=latency_ms,
            backend=self.name,
            rationale=f"single-pass logit readout over {len(options)} options ({self.model})",
        )

    def probe_presence(
        self,
        *,
        state: str,
        field_name: str,
        field_type: str,
    ) -> tuple[float, float]:
        """Clairic-style single-forward-pass `p_null` gate (`Y` = present, `N` = absent/null)."""
        prompt = (
            f"[CONTEXT]\n{state[:6000].strip()}\n\n"
            f"[PRESENCE CHECK]\n"
            f"Does the CONTEXT above explicitly specify a value for `{field_name}` (type: {field_type})?\n"
            f"Answer ONLY Y (explicitly present) or N (not mentioned / absent).\n"
            f"Answer:"
        )
        chat_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a strict Clairic presence detector. Output ONLY a single uppercase letter: "
                    "Y if the requested field is explicitly stated in CONTEXT, or N if it is NOT mentioned."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        raw_lp, latency_ms = self._single_token_logprobs(prompt, chat_messages=chat_msgs)
        probs = self._score_labels(raw_lp, {"Y": "present", "N": "absent"})
        p_null = float(probs.get("absent", 0.5))
        return round(p_null, 4), latency_ms

    def extract_slot(
        self,
        *,
        state: str,
        field_name: str,
        field_type: str,
    ) -> tuple[Any, float]:
        """Isolated tiny-slot extraction (invoked ONLY when `p_null < null_threshold`)."""
        t0 = time.perf_counter()
        prompt = (
            f"[CONTEXT]\n{state[:6000].strip()}\n\n"
            f"Extract ONLY the value for `{field_name}` (type: {field_type}). "
            f"Output ONLY the raw value with no label and no explanation. If type is list, use comma-separated items."
        )
        msgs = [
            {
                "role": "system",
                "content": "Extract ONLY the exact requested value from CONTEXT. Output raw value only, no label, no prose.",
            },
            {
                "role": "user",
                "content": "[CONTEXT]\nParse input.csv and save output to /app/summary.json.\n\nExtract ONLY the value for `deliverable_paths` (type: list). Output ONLY the raw value.",
            },
            {"role": "assistant", "content": "/app/summary.json"},
            {"role": "user", "content": prompt},
        ]
        raw_text = ""
        if self.use_chat_endpoint:
            try:
                resp = self._post_json(
                    "/completions",
                    {
                        "model": self.model,
                        "prompt": self._render_chatml_no_think(msgs),
                        "max_tokens": 48,
                        "temperature": 0.0,
                        "stop": ["<|im_end|>", "\n"],
                        "cache_prompt": True,
                    },
                )
                raw_text = str(((resp.get("choices") or [{}])[0]).get("text") or "")
            except urllib.error.HTTPError as exc:
                if exc.code not in (404, 405):
                    raise
                resp = self._post_json(
                    "/chat/completions",
                    {
                        "model": self.model,
                        "messages": msgs,
                        "max_tokens": 48,
                        "temperature": 0.0,
                        "stop": ["\n"],
                        "reasoning_effort": "off",
                        "chat_template_kwargs": {"enable_thinking": False},
                        "cache_prompt": True,
                    },
                )
                raw_text = str((((resp.get("choices") or [{}])[0]).get("message") or {}).get("content") or "")
        else:
            resp = self._post_json(
                "/completions",
                {
                    "model": self.model,
                    "prompt": prompt + f"\n{field_name}:",
                    "max_tokens": 48,
                    "temperature": 0.0,
                    "stop": ["\n"],
                    "cache_prompt": True,
                },
            )
            raw_text = str(((resp.get("choices") or [{}])[0]).get("text") or "")
        # Strip accidental `field_name:` prefix if echoed
        raw_text = re.sub(rf"^\s*{re.escape(field_name)}\s*:\s*", "", raw_text, flags=re.IGNORECASE).strip()
        return _coerce_typed_value(raw_text, field_type), round((time.perf_counter() - t0) * 1000, 2)


class JevSystemOneBackend:
    """Native client for TypeSafe AI's `JevAgentHarness` `POST /v1/systemone` API."""

    name = "jev-systemone-http"

    def __init__(self, api_base: str, *, api_key: str = "none", timeout: float = 15.0):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._heuristic = HeuristicSystemOneBackend()

    def _call_systemone(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "fh2-jev-client/0.4",
        }
        if self.api_key and self.api_key != "none":
            headers["Authorization"] = f"Bearer {self.api_key}"
        endpoint = self.api_base if self.api_base.endswith("/v1/systemone") else f"{self.api_base}/v1/systemone"
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with _open_url(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body, round((time.perf_counter() - t0) * 1000, 2)

    def decide_options(
        self,
        *,
        state: str,
        question: str,
        options: list[str],
        threshold: float = 0.72,
    ) -> DecisionResult:
        mode = "binary" if len(options) == 2 else "select"
        body, latency_ms = self._call_systemone(
            {
                "type": mode,
                "state": state[:6000],
                "question": question,
                "options": options,
            }
        )
        probs_raw = body.get("probabilities") or {}
        if isinstance(probs_raw, dict) and probs_raw:
            probs = {str(k): round(float(v), 6) for k, v in probs_raw.items()}
        else:
            choice_s = str(body.get("choice") or options[0])
            conf_s = float(body.get("confidence") or 0.5)
            rem = max(0.0, (1.0 - conf_s) / max(1, len(options) - 1))
            probs = {opt: round(conf_s if opt == choice_s else rem, 6) for opt in options}
        choice = str(body.get("choice") or max(probs, key=lambda k: probs[k]))
        conf = float(body.get("confidence") if body.get("confidence") is not None else probs.get(choice, 0.5))
        return DecisionResult(
            choice=choice,
            probabilities=probs,
            confidence=round(conf, 4),
            deferred=conf < threshold,
            latency_ms=float(body.get("latency_ms") or latency_ms),
            backend=self.name,
            rationale=str(body.get("rationale") or "native /v1/systemone readout"),
        )

    def probe_presence(
        self,
        *,
        state: str,
        field_name: str,
        field_type: str,
    ) -> tuple[float, float]:
        res = self.decide_options(
            state=state,
            question=f"Is field `{field_name}` ({field_type}) explicitly present in state?",
            options=["present", "absent"],
            threshold=0.5,
        )
        return round(float(res.probabilities.get("absent", 0.5)), 4), res.latency_ms

    def extract_slot(
        self,
        *,
        state: str,
        field_name: str,
        field_type: str,
    ) -> tuple[Any, float]:
        # `/v1/systemone` is pure classification, so delegate slot extraction to deterministic extractor
        return self._heuristic.extract_slot(state=state, field_name=field_name, field_type=field_type)


class HeuristicSystemOneBackend:
    """Zero-dependency `<1ms` local fallback so `fh2 v4` works out-of-the-box without a live sidecar."""

    name = "heuristic-system1"

    def decide_options(
        self,
        *,
        state: str,
        question: str,
        options: list[str],
        threshold: float = 0.72,
    ) -> DecisionResult:
        t0 = time.perf_counter()
        low_q = question.lower()
        low_s = state.lower()
        scores: dict[str, float] = {opt: 0.1 for opt in options}

        if set(options) == {"fast_exec", "structured_eng", "deep_algo"}:
            m_diff = re.search(r"difficulty:\s*(easy|medium|hard)", low_s)
            m_cat = re.search(r"category:\s*([a-z0-9_\-]+)", low_s)
            prof = route_task(
                state,
                difficulty=m_diff.group(1) if m_diff else "medium",
                category=m_cat.group(1) if m_cat else "general",
            )
            scores[prof.tier] = 2.6
            rationale = f"router heuristic -> {prof.rationale}"

        elif set(options) == {"transient_retry", "logic_bug", "tunnel_down"}:
            if any(k in low_s for k in ("530", "nodename nor servname", "connection refused", "tunnel", "dns", "1033")):
                scores["tunnel_down"] = 3.2
                rationale = "detected tunnel/DNS/530 outage signature"
            elif any(k in low_s for k in ("502", "503", "504", "520", "522", "524", "timeout", "timed out", "rate limit", "429")):
                scores["transient_retry"] = 2.8
                rationale = "detected transient HTTP/timeout error"
            else:
                scores["logic_bug"] = 2.4
                rationale = "classified as deterministic code/test logic error"

        elif set(options) == {"continue", "switch_strategy", "escalate"}:
            err_hits = len(re.findall(r"\[error\]|error:|traceback|exit_code=[1-9]", low_s))
            repeat_hit = "repeated_same_action=true" in low_s or "identical consecutive" in low_s
            near_cap = "turn_ratio>=0.8" in low_s
            if repeat_hit and err_hits >= 3:
                scores["escalate"] = 2.9
                rationale = "repeated failing action loop -> escalate"
            elif repeat_hit or err_hits >= 3 or near_cap:
                scores["switch_strategy"] = 2.5
                rationale = f"stalled progress (errors={err_hits}, repeat={repeat_hit}) -> switch_strategy"
            else:
                scores["continue"] = 2.6
                rationale = "progress healthy -> continue"

        elif set(options) == {"pass", "revise", "escalate"}:
            has_fail = any(
                k in low_s
                for k in (
                    "exit_code=1",
                    "exit_code=2",
                    "missing deliverable",
                    "does not exist",
                    "syntax error",
                    "failed",
                    "assertionerror",
                    "traceback",
                    "needs_followup=true",
                )
            )
            severe_block = any(
                k in low_s
                for k in ("max_turns", "max_wall_s", "revision_cap_reached", "530", "tunnel_down")
            )
            if severe_block and has_fail:
                scores["escalate"] = 2.7
                rationale = "verification failed at budget cap -> escalate"
            elif has_fail:
                scores["revise"] = 2.7
                rationale = "verification detected fixable deliverable/test failure -> revise"
            else:
                scores["pass"] = 2.8
                rationale = "no failing checks or missing deliverables detected -> pass"

        elif set(options) == {"healthy_progress", "wake_freehand_drift", "ready_for_signoff"}:
            # Passive Drift Watchdog (fh2 v5): wake FreeHand ONLY on genuine drift!
            repeated = "repeated_loop=true" in low_s
            m_err = re.search(r"recent_errors=(\d+)", low_s)
            err_n = int(m_err.group(1)) if m_err else 0
            m_tr = re.search(r"turn_ratio=([0-9.]+)", low_s)
            tr = float(m_tr.group(1)) if m_tr else 0.0
            no_edits = "modified_count=0" in low_s
            tests_green = "tests_green=true" in low_s
            if tests_green and not no_edits and err_n == 0 and not repeated:
                scores["ready_for_signoff"] = 2.9
                rationale = "edits present & tests green -> ready_for_signoff"
            elif repeated or err_n >= 2 or (no_edits and tr >= 0.55):
                scores["wake_freehand_drift"] = 2.9
                rationale = f"drift signal (repeated={repeated}, errors={err_n}, no_edits={no_edits}, tr={tr:.2f}) -> wake_freehand_drift"
            else:
                scores["healthy_progress"] = 2.8
                rationale = "worker making clean local progress -> healthy_progress"

        else:
            # Generic lexical overlap fallback
            for opt in options:
                toks = [t for t in re.split(r"[\W_]+", opt.lower()) if len(t) >= 3]
                hits = sum(1 for t in toks if t in low_s or t in low_q)
                scores[opt] = 0.5 + hits * 1.1
            rationale = "lexical heuristic decision"

        probs = _softmax_logits(scores, temperature=1.0)
        choice = max(probs, key=lambda k: probs[k])
        conf = float(probs[choice])
        return DecisionResult(
            choice=choice,
            probabilities=probs,
            confidence=round(conf, 4),
            deferred=conf < threshold,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            backend=self.name,
            rationale=rationale,
        )

    def _heuristic_extract_raw(self, state: str, field_name: str, field_type: str) -> Any:
        fn = field_name.lower()
        ft = (field_type or "text").lower()

        # 1. Explicit `key: value` or `key = value` match
        m_kv = re.search(rf"(?im)^\s*{re.escape(field_name)}\s*[:=]\s*(.+)$", state)
        if m_kv:
            return _coerce_typed_value(m_kv.group(1), ft)

        # 2. Deliverable / file paths
        if ft == "path" or "path" in fn or "file" in fn or "deliverable" in fn:
            paths = re.findall(
                r"(?:`|\")?(/[A-Za-z0-9_.\-/]+\.[A-Za-z0-9]{1,8}|[A-Za-z0-9_\-/]+\.(?:py|json|txt|csv|md|sh|c|cpp|rs|parquet|db|yaml|yml))(?:`|\")?",
                state,
            )
            dedup = list(dict.fromkeys(p.strip() for p in paths if p.strip()))
            if not dedup:
                return None
            return dedup if ft == "list" else dedup[0]

        # 3. Error cause / root error line
        if "error" in fn or "cause" in fn or "exception" in fn:
            m_err = re.search(
                r"([A-Za-z_]*Error:\s*[^\n]+|ERROR:\s*[^\n]+|FAILED\s+[^\n]+|exit_code=[1-9]\d*)",
                state,
            )
            return m_err.group(1).strip() if m_err else None

        # 4. Number / exit code / port / count
        if ft == "number":
            m_num = re.search(rf"(?i){re.escape(fn)}[^0-9\-]{{0,12}}(-?\d+(?:\.\d+)?)", state)
            if m_num:
                return _coerce_typed_value(m_num.group(1), "number")
            return None

        # 5. Boolean
        if ft == "boolean":
            m_bool = re.search(rf"(?i){re.escape(fn)}\s*[:=]?\s*(true|false|yes|no)", state)
            if m_bool:
                return _coerce_typed_value(m_bool.group(1), "boolean")
            return None

        return None

    def probe_presence(
        self,
        *,
        state: str,
        field_name: str,
        field_type: str,
    ) -> tuple[float, float]:
        t0 = time.perf_counter()
        val = self._heuristic_extract_raw(state, field_name, field_type)
        p_null = 0.08 if val is not None else 0.92
        return p_null, round((time.perf_counter() - t0) * 1000, 3)

    def extract_slot(
        self,
        *,
        state: str,
        field_name: str,
        field_type: str,
    ) -> tuple[Any, float]:
        t0 = time.perf_counter()
        val = self._heuristic_extract_raw(state, field_name, field_type)
        return val, round((time.perf_counter() - t0) * 1000, 3)


class SystemOneEngine:
    """Unified `fh2 v4` System-1 Decision & Clairic-style Extraction Engine."""

    def __init__(
        self,
        backend: SystemOneBackend | None = None,
        *,
        confidence_threshold: float = 0.72,
        null_threshold: float = 0.55,
        fallback: SystemOneBackend | None = None,
    ):
        self.backend: SystemOneBackend = backend or HeuristicSystemOneBackend()
        self.fallback: SystemOneBackend = fallback or HeuristicSystemOneBackend()
        self.confidence_threshold = float(confidence_threshold)
        self.null_threshold = float(null_threshold)

    def snapshot_usage(self) -> dict[str, int]:
        fn = getattr(self.backend, "snapshot_usage", None)
        if callable(fn):
            return dict(fn())
        return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    @classmethod
    def from_url(
        cls,
        url: str | None,
        *,
        mode: str = "auto",
        model: str = "lfm3-1.7b",
        api_key: str = "none",
        confidence_threshold: float = 0.72,
        null_threshold: float = 0.55,
    ) -> "SystemOneEngine":
        if not url:
            return cls(
                HeuristicSystemOneBackend(),
                confidence_threshold=confidence_threshold,
                null_threshold=null_threshold,
            )
        m = mode.strip().lower()
        if m == "jev" or (m == "auto" and url.rstrip("/").endswith("/systemone")):
            backend: SystemOneBackend = JevSystemOneBackend(url, api_key=api_key)
        else:
            backend = SinglePassLogprobBackend(url, model=model, api_key=api_key)
        return cls(
            backend,
            confidence_threshold=confidence_threshold,
            null_threshold=null_threshold,
        )

    def decide(
        self,
        *,
        state: str,
        question: str,
        options: list[str],
        threshold: float | None = None,
    ) -> DecisionResult:
        tau = self.confidence_threshold if threshold is None else float(threshold)
        try:
            return self.backend.decide_options(
                state=state,
                question=question,
                options=options,
                threshold=tau,
            )
        except Exception:  # noqa: BLE001
            if self.backend is not self.fallback:
                return self.fallback.decide_options(
                    state=state,
                    question=question,
                    options=options,
                    threshold=tau,
                )
            raise

    def extract(
        self,
        *,
        state: str,
        schema: dict[str, str],
        null_threshold: float | None = None,
    ) -> dict[str, ExtractionField]:
        """Clairic-style `p_null`-gated extraction across typed schema fields."""
        ntau = self.null_threshold if null_threshold is None else float(null_threshold)
        out: dict[str, ExtractionField] = {}
        for field_name, field_type in schema.items():
            try:
                p_null, lat_probe = self.backend.probe_presence(
                    state=state,
                    field_name=field_name,
                    field_type=field_type,
                )
                active_backend = self.backend
            except Exception:  # noqa: BLE001
                p_null, lat_probe = self.fallback.probe_presence(
                    state=state,
                    field_name=field_name,
                    field_type=field_type,
                )
                active_backend = self.fallback

            if p_null >= ntau:
                out[field_name] = ExtractionField(
                    name=field_name,
                    field_type=field_type,
                    value=None,
                    p_null=round(p_null, 4),
                    confidence=round(p_null, 4),
                    guess=None,
                    latency_ms=lat_probe,
                    backend=active_backend.name,
                )
                continue

            try:
                val, lat_slot = active_backend.extract_slot(
                    state=state,
                    field_name=field_name,
                    field_type=field_type,
                )
            except Exception:  # noqa: BLE001
                val, lat_slot = self.fallback.extract_slot(
                    state=state,
                    field_name=field_name,
                    field_type=field_type,
                )

            if val is None:
                eff_p_null = max(p_null, ntau)
                out[field_name] = ExtractionField(
                    name=field_name,
                    field_type=field_type,
                    value=None,
                    p_null=round(eff_p_null, 4),
                    confidence=round(eff_p_null, 4),
                    guess=None,
                    latency_ms=round(lat_probe + lat_slot, 2),
                    backend=active_backend.name,
                )
            else:
                out[field_name] = ExtractionField(
                    name=field_name,
                    field_type=field_type,
                    value=val,
                    p_null=round(p_null, 4),
                    confidence=round(1.0 - p_null, 4),
                    guess=val,
                    latency_ms=round(lat_probe + lat_slot, 2),
                    backend=active_backend.name,
                )
        return out

    # ------------------------------------------------------------------
    # 4 Andorra-One / Jev Harness Micro-Decisions
    # ------------------------------------------------------------------

    def decide_routing(
        self,
        instruction: str,
        *,
        difficulty: str = "medium",
        category: str = "general",
        initial_files: list[str] | None = None,
    ) -> RoutingDecision:
        """[routing] Pick execution tier, recommended graph, and pruned tool schema."""
        base_prof: TaskProfile = route_task(instruction, difficulty=difficulty, category=category)
        state = (
            f"difficulty: {difficulty}\n"
            f"category: {category}\n"
            f"initial_files: {', '.join(initial_files or [])}\n"
            f"instruction:\n{instruction[:3000]}"
        )
        dec = self.decide(
            state=state,
            question=(
                "Select the optimal Qwen4-35B-A3B execution tier:\n"
                "- fast_exec: easy, single-file, direct CLI/config/log tasks.\n"
                "- structured_eng: medium multi-step engineering, parsing, DB, git, or data tasks.\n"
                "- deep_algo: hard cryptography, math, SAT/solvers, compilers, or concurrency."
            ),
            options=["fast_exec", "structured_eng", "deep_algo"],
        )
        tier = base_prof.tier if dec.deferred else dec.choice
        # Safety guardrails (`fh2 v4.3`): prevent downgrading Hard/Medium tasks below their safe floor
        diff_norm = (difficulty or "medium").strip().lower()
        if diff_norm == "hard" and tier != "deep_algo":
            tier = "deep_algo"
        elif diff_norm == "medium" and tier == "fast_exec":
            tier = base_prof.tier if base_prof.tier in ("structured_eng", "deep_algo") else "structured_eng"

        if tier == "fast_exec":
            # Prune rarely used tools (`delegate_subagent`, `load_skill`) to save prefill tokens
            return RoutingDecision(
                tier="fast_exec",
                reasoning_effort="off",
                max_turns=10,
                max_tokens=3072,
                reasoning_schedule={1: ("off", 3072)},
                allowed_tools=["read_file", "edit_file", "write_file", "run_cmd", "update_todos"],
                recommended_graph="fast_fix",
                decision=dec,
                gen_high_turns=0,
                fix_high_turns=0,
                min_reasoning_effort="off",
            )
        if tier == "deep_algo":
            is_hard = diff_norm == "hard"
            return RoutingDecision(
                tier="deep_algo",
                reasoning_effort="high",
                max_turns=15 if is_hard else 14,
                max_tokens=6144 if is_hard else 5120,
                reasoning_schedule={
                    1: ("high", 4096 if is_hard else 3584),
                    5 if is_hard else 4: ("low", 6144 if is_hard else 5120),
                },
                allowed_tools=[
                    "read_file",
                    "edit_file",
                    "write_file",
                    "run_cmd",
                    "update_todos",
                    "load_skill",
                ],
                recommended_graph="plan_build_verify",
                decision=dec,
                gen_high_turns=4 if is_hard else 3,
                fix_high_turns=3 if is_hard else 2,
                min_reasoning_effort="low",
            )
        return RoutingDecision(
            tier="structured_eng",
            reasoning_effort="low",
            max_turns=13,
            max_tokens=4096,
            reasoning_schedule={1: ("low", 2560), 4: ("off", 4096)},
            allowed_tools=[
                "read_file",
                "edit_file",
                "write_file",
                "run_cmd",
                "update_todos",
                "load_skill",
            ],
            recommended_graph="plan_build_verify",
            decision=dec,
            gen_high_turns=0,
            fix_high_turns=2,
            min_reasoning_effort="off",
        )

    def decide_verification(
        self,
        *,
        instruction: str,
        deliverable_summary: str,
        verify_output: str = "",
        audit_findings: list[str] | None = None,
        revision_count: int = 0,
        max_revisions: int = 2,
    ) -> DecisionResult:
        """[verification] Judge whether the current workspace satisfies the spec or needs revision."""
        findings_txt = "\n".join(f"- {f[:200]}" for f in (audit_findings or [])[:6]) or "(none)"
        cap_flag = "revision_cap_reached" if revision_count >= max_revisions else "revisions_remaining"
        state = (
            f"status_flag: {cap_flag} ({revision_count}/{max_revisions})\n"
            f"needs_followup={str(bool(audit_findings)).lower()}\n"
            f"instruction:\n{instruction[:900]}\n\n"
            f"deliverables:\n{deliverable_summary[:900]}\n\n"
            f"verify_output:\n{verify_output[:600]}\n\n"
            f"audit_findings:\n{findings_txt}"
        )
        return self.decide(
            state=state,
            question="Does the implementation satisfy all public requirements and checks?",
            options=["pass", "revise", "escalate"],
        )

    def decide_recovery(self, error_text: str) -> DecisionResult:
        """[recovery] Classify an error into transient retry, code logic bug, or tunnel outage."""
        return self.decide(
            state=error_text[:3000],
            question="Classify this failure so the harness can pick the right recovery strategy:",
            options=["transient_retry", "logic_bug", "tunnel_down"],
        )

    def decide_bounds(
        self,
        *,
        recent_actions: list[str],
        recent_errors: list[str],
        turn: int,
        max_turns: int,
    ) -> DecisionResult:
        """[bounds] Early loop / thrashing detector inside the worker tool loop."""
        repeated = len(recent_actions) >= 2 and recent_actions[-1] == recent_actions[-2]
        if not repeated and len(recent_actions) >= 4:
            # Detect A -> B -> A -> B oscillation
            repeated = recent_actions[-1] == recent_actions[-3] and recent_actions[-2] == recent_actions[-4]
        turn_ratio = turn / max(1, max_turns)
        state = (
            f"turn={turn}/{max_turns} turn_ratio={turn_ratio:.2f} "
            f"{'turn_ratio>=0.8' if turn_ratio >= 0.8 else 'turn_ratio<0.8'}\n"
            f"repeated_same_action={str(repeated).lower()}\n"
            f"recent_actions:\n" + "\n".join(f"- {a}" for a in recent_actions[-6:]) + "\n\n"
            f"recent_errors:\n" + ("\n".join(f"- {e[:240]}" for e in recent_errors[-5:]) or "(none)")
        )
        return self.decide(
            state=state,
            question=(
                "Decide worker control action:\n"
                "- continue: healthy progress, no repeated failures.\n"
                "- switch_strategy: repeated identical action or >=2 errors, needs a different approach.\n"
                "- escalate: stuck in a failing loop near turn limit."
            ),
            options=["continue", "switch_strategy", "escalate"],
        )

    def decide_drift_watchdog(
        self,
        *,
        problem_digest: str,
        plan_summary: str,
        recent_actions: list[str],
        modified_files: list[str],
        diff_summary: str,
        recent_errors: int,
        turn: int,
        max_turns: int,
        repeated_loop: bool = False,
        tests_green: bool = False,
    ) -> DecisionResult:
        """[drift_watchdog] fh2 v5 Passive Local Watchdog: wake FreeHand ONLY on genuine drift."""
        turn_ratio = turn / max(1, max_turns)
        state = (
            f"turn={turn}/{max_turns} turn_ratio={turn_ratio:.2f} "
            f"modified_count={len(modified_files)} recent_errors={recent_errors} "
            f"repeated_loop={str(repeated_loop).lower()} tests_green={str(tests_green).lower()}\n"
            f"modified_files: {modified_files[:8]}\n"
            f"problem_digest:\n{problem_digest[:500]}\n\n"
            f"plan_summary:\n{plan_summary[:400]}\n\n"
            f"recent_actions:\n" + ("\n".join(f"- {a}" for a in recent_actions[-5:]) or "(none)") + "\n\n"
            f"diff_summary:\n{diff_summary[:600] or '(no edits yet)'}"
        )
        return self.decide(
            state=state,
            question=(
                "Passive FreeHand drift watchdog decision:\n"
                "- healthy_progress: worker is exploring/editing on track; keep FreeHand asleep (0 tokens).\n"
                "- wake_freehand_drift: worker is looping, editing wrong files, stuck with >=2 errors, or wandering read-only past mid-budget; wake FreeHand to steer.\n"
                "- ready_for_signoff: fix is implemented and locally verified; ready for FreeHand final review."
            ),
            options=["healthy_progress", "wake_freehand_drift", "ready_for_signoff"],
        )


# ----------------------------------------------------------------------
# JevAgentHarness Error-State + Clairic SFT Dataset Exporter
# ----------------------------------------------------------------------


def export_error_state_sft_dataset(
    benchmarks_root: Path | str,
    out_jsonl: Path | str,
) -> dict[str, Any]:
    """Convert real `benchmarks/` runs into zero-leakage Jev + Clairic SFT JSONL for LFM3-1.7B LoRA.

    Strictly reads ONLY public `review_packet.json` and `results.jsonl` binary outcome labels.
    NEVER reads `solution.*` or `tests/test_outputs.py`.
    """
    broot = Path(benchmarks_root)
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    counts_by_task: dict[str, int] = {
        "decision:routing": 0,
        "decision:verification": 0,
        "decision:bounds": 0,
        "extraction:clairic_deliverables": 0,
    }
    sources_scanned: list[str] = []

    run_dirs = [
        broot / "full_50_qwen4rs",
        broot / "full_50_qwen4rs_v2",
        broot / "full_50_v4_colab",
        broot / "tbench_runs",
        broot / "tbench_v2_runs",
    ]

    for rdir in run_dirs:
        res_file = rdir / "results.jsonl"
        if not res_file.is_file():
            continue
        sources_scanned.append(rdir.name)
        for line in res_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            task_id = str(row.get("task_id") or "")
            if not task_id:
                continue
            passed = bool(row.get("passed"))
            difficulty = str(row.get("difficulty") or "medium")
            category = str(row.get("category") or "general")
            turns = int(row.get("turns") or 0)
            used_followup = bool(row.get("used_followup_chunk"))

            pkt_path = rdir / task_id / "review_packet.json"
            pkt: dict[str, Any] = {}
            if pkt_path.is_file():
                try:
                    pkt = json.loads(pkt_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pkt = {}

            instr = str(pkt.get("instruction_excerpt") or f"Task {task_id} ({difficulty}, {category})")
            expected_paths = list(pkt.get("expected_paths") or [])
            audit = pkt.get("audit") or {}
            previews = pkt.get("deliverable_previews") or {}
            traj_tail = str(pkt.get("trajectory_tail") or "")
            summary = str(pkt.get("worker_summary") or "")

            # 1. Routing decision sample
            router_tier = str(row.get("router_tier") or "")
            if not router_tier:
                router_tier = route_task(instr, difficulty=difficulty, category=category).tier
            # Error-state correction: if an easy/fast_exec task failed, bump ideal label to structured_eng
            ideal_tier = router_tier
            if not passed and router_tier == "fast_exec":
                ideal_tier = "structured_eng"
            elif not passed and difficulty == "hard":
                ideal_tier = "deep_algo"
            records.append(
                {
                    "task": "decision:routing",
                    "source": f"{rdir.name}/{task_id}",
                    "options": ["fast_exec", "structured_eng", "deep_algo"],
                    "label": ideal_tier,
                    "state": f"difficulty: {difficulty}\ncategory: {category}\ninstruction:\n{instr[:2000]}",
                    "question": "Select the optimal Qwen4-35B-A3B execution tier for this coding task:",
                }
            )
            counts_by_task["decision:routing"] += 1

            # 2. Verification decision sample (when review_packet exists)
            if pkt:
                prev_str = "\n".join(f"--- {k} ---\n{str(v)[:500]}" for k, v in list(previews.items())[:4])
                findings = list(audit.get("findings") or [])
                if passed:
                    v_label = "pass"
                elif turns >= 12 or used_followup:
                    v_label = "escalate"
                else:
                    v_label = "revise"
                records.append(
                    {
                        "task": "decision:verification",
                        "source": f"{rdir.name}/{task_id}",
                        "options": ["pass", "revise", "escalate"],
                        "label": v_label,
                        "state": (
                            f"instruction:\n{instr[:1500]}\n\n"
                            f"expected_paths: {expected_paths}\n"
                            f"audit_findings: {findings}\n"
                            f"turns: {turns}\n"
                            f"deliverables:\n{prev_str}\n\n"
                            f"worker_summary:\n{summary[:600]}"
                        ),
                        "question": "Does the implementation satisfy all public requirements and checks?",
                    }
                )
                counts_by_task["decision:verification"] += 1

                # 3. Bounds / error-state trajectory sample
                err_count = len(re.findall(r"\[ERROR\]|ERROR:|exit_code=[1-9]|Traceback", traj_tail))
                if not passed and (turns >= 10 or err_count >= 2):
                    b_label = "escalate" if turns >= 12 else "switch_strategy"
                elif not passed and err_count >= 1:
                    b_label = "switch_strategy"
                else:
                    b_label = "continue"
                records.append(
                    {
                        "task": "decision:bounds",
                        "source": f"{rdir.name}/{task_id}",
                        "options": ["continue", "switch_strategy", "escalate"],
                        "label": b_label,
                        "state": (
                            f"task={task_id} difficulty={difficulty} turns={turns} "
                            f"error_signals={err_count} used_followup={used_followup}\n"
                            f"trajectory_tail:\n{traj_tail[-1800:]}"
                        ),
                        "question": "Should the coding worker continue normally, switch strategy, or escalate?",
                    }
                )
                counts_by_task["decision:bounds"] += 1

                # 4. Clairic-style deliverable extraction sample (includes p_null positive AND negative)
                has_paths = bool(expected_paths)
                records.append(
                    {
                        "task": "extraction:clairic_deliverables",
                        "source": f"{rdir.name}/{task_id}",
                        "field_name": "deliverable_paths",
                        "field_type": "list",
                        "p_null_target": 0.0 if has_paths else 1.0,
                        "value": expected_paths if has_paths else None,
                        "state": instr[:2200],
                    }
                )
                counts_by_task["extraction:clairic_deliverables"] += 1

    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "output_path": str(out_path),
        "total_records": len(records),
        "counts_by_task": counts_by_task,
        "sources_scanned": sources_scanned,
    }


def export_v5_sft_dataset(
    benchmarks_root: Path | str,
    state_dir: Path | str,
    out_jsonl: Path | str,
) -> dict[str, Any]:
    """Curate expanded 100-run zero-leakage SFT dataset (`v2`) for LFM3-1.7B LoRA retraining.

    Combines:
      1. All Terminal-Bench runs (including `full_50_v44_colab` + earlier TB suites).
      2. All 50 SWE-bench Verified runs (`swebench_verified_50_v44/results.jsonl` + `clean_regrade_results.json`).
      3. Real live Carbon consult & Goldfish review tickets (`.fh2/consult_queue_swe/req_*.json`)
         to train the new `decision:drift_watchdog` task (`healthy_progress` / `wake_freehand_drift` / `ready_for_signoff`).

    Strictly zero-leakage: NEVER reads ground-truth SWE-bench `patch`, `test_patch`, `FAIL_TO_PASS`, or `hints_text`.
    """
    broot = Path(benchmarks_root)
    sdir = Path(state_dir)
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Start with all legacy TB records from export_error_state_sft_dataset
    tmp_base = out_path.with_suffix(".base_tmp.jsonl")
    base_rep = export_error_state_sft_dataset(broot, tmp_base)
    records: list[dict[str, Any]] = [
        json.loads(ln) for ln in tmp_base.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    tmp_base.unlink(missing_ok=True)

    counts_by_task: dict[str, int] = dict(base_rep.get("counts_by_task") or {})
    counts_by_task.setdefault("decision:drift_watchdog", 0)
    sources_scanned: list[str] = list(base_rep.get("sources_scanned") or [])

    # 1. Add Terminal-Bench `full_50_v44_colab` runs (routing + verification + bounds + drift_watchdog)
    tb_v44 = broot / "full_50_v44_colab"
    if (tb_v44 / "results.jsonl").is_file():
        sources_scanned.append("full_50_v44_colab")
        for ln in (tb_v44 / "results.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            tid = str(row.get("task_id") or "")
            if not tid:
                continue
            passed = bool(row.get("passed"))
            diff = str(row.get("difficulty") or "medium")
            cat = str(row.get("category") or "general")
            turns = int(row.get("turns") or 0)
            cc = int(row.get("frontier_consults") or row.get("carbon_consults") or 0)
            pkt_path = tb_v44 / tid / "review_packet.json"
            pkt = json.loads(pkt_path.read_text(encoding="utf-8")) if pkt_path.is_file() else {}
            instr = str(pkt.get("instruction_excerpt") or f"Terminal-Bench task {tid} ({diff}, {cat})")
            traj_tail = str(pkt.get("trajectory_tail") or "")
            err_n = len(re.findall(r"\[ERROR\]|ERROR:|exit_code=[1-9]|Traceback", traj_tail))

            # Routing sample
            tier = route_task(instr, difficulty=diff, category=cat).tier
            if not passed and tier == "fast_exec":
                tier = "structured_eng"
            elif not passed and diff == "hard":
                tier = "deep_algo"
            records.append(
                {
                    "task": "decision:routing",
                    "source": f"full_50_v44_colab/{tid}",
                    "options": ["fast_exec", "structured_eng", "deep_algo"],
                    "label": tier,
                    "state": f"difficulty: {diff}\ncategory: {cat}\ninstruction:\n{instr[:1800]}",
                    "question": "Select the optimal Qwen4-35B-A3B execution tier for this coding task:",
                }
            )
            counts_by_task["decision:routing"] = counts_by_task.get("decision:routing", 0) + 1

            # Drift watchdog sample from real TB v4.4 trajectory outcome
            max_t = 16 if diff == "hard" else (14 if diff == "medium" else 10)
            tr = turns / max(1, max_t)
            if passed and cc == 0:
                w_label = "ready_for_signoff" if tr >= 0.4 else "healthy_progress"
            elif not passed or cc > 0:
                w_label = "wake_freehand_drift"
            else:
                w_label = "healthy_progress"
            records.append(
                {
                    "task": "decision:drift_watchdog",
                    "source": f"full_50_v44_colab/{tid}",
                    "options": ["healthy_progress", "wake_freehand_drift", "ready_for_signoff"],
                    "label": w_label,
                    "state": (
                        f"turn={turns}/{max_t} turn_ratio={tr:.2f} modified_count={len(pkt.get('expected_paths') or [])} "
                        f"recent_errors={err_n} repeated_loop=false tests_green={str(passed).lower()}\n"
                        f"problem_digest:\n{instr[:500]}\n\n"
                        f"trajectory_tail:\n{traj_tail[-900:]}"
                    ),
                    "question": "Passive FreeHand drift watchdog decision:",
                }
            )
            counts_by_task["decision:drift_watchdog"] += 1

    # 2. Add 50 SWE-bench Verified runs + clean re-grade labels + live consult queue trajectories
    swe_dir = broot / "swebench_verified_50_v44"
    if (swe_dir / "results.jsonl").is_file():
        sources_scanned.append("swebench_verified_50_v44")
        clean_map: dict[str, dict[str, Any]] = {}
        clean_path = swe_dir / "clean_regrade_results.json"
        if clean_path.is_file():
            for cr in json.loads(clean_path.read_text(encoding="utf-8")):
                clean_map[cr["instance_id"]] = cr

        # Index public consult queue tickets by instance_id (contains ONLY public problem statement, diff, tried_so_far)
        q_dir = sdir / "consult_queue_swe"
        tickets_by_iid: dict[str, list[dict[str, Any]]] = {}
        if q_dir.is_dir():
            sources_scanned.append("consult_queue_swe")
            for rf in sorted(q_dir.glob("req_*.json")):
                try:
                    rq = json.loads(rf.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                cid = str(rq.get("chunk_id") or "")
                m_cid = re.match(r"^swe50-(.+)-(builder|goldfish|fixer)$", cid)
                if not m_cid:
                    continue
                iid_key, phase = m_cid.group(1), m_cid.group(2)
                rid = str(rq.get("request_id") or "")
                resp_p = q_dir / f"resp_{rid}.json"
                resp_txt = ""
                if resp_p.is_file():
                    try:
                        rd = json.loads(resp_p.read_text(encoding="utf-8"))
                        resp_txt = str(rd.get("advice") or rd.get("answer") or "").strip()
                    except json.JSONDecodeError:
                        pass
                tickets_by_iid.setdefault(iid_key, []).append(
                    {"phase": phase, "req": rq, "resp": resp_txt}
                )

        for ln in (swe_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            iid = str(row.get("instance_id") or "")
            repo = str(row.get("repo") or "")
            swe_diff = str(row.get("swe_difficulty") or "15 min - 1 hour")
            fh2_diff = str(row.get("fh2_difficulty") or "medium")
            turns = int(row.get("turns") or 0)
            patch_bytes = int(row.get("patch_bytes") or 0)
            cr = clean_map.get(iid) or {}
            resolved = bool(cr.get("clean_resolved") or row.get("resolved"))
            f2p_ok = bool(cr.get("f2p_passed") or resolved)

            pfile = swe_dir / iid / "model.patch"
            patch_txt = pfile.read_text(encoding="utf-8", errors="replace")[:900] if pfile.is_file() else ""
            tickets = tickets_by_iid.get(iid) or []

            # Extract public problem digest from first ticket if available
            prob_digest = f"SWE-bench {repo} ({iid}, {swe_diff})"
            if tickets:
                err_snip = str(tickets[0]["req"].get("error_or_snippet") or "")
                prob_digest = err_snip[:700]

            # A) Routing sample for SWE-bench repos
            if swe_diff == "<15 min fix":
                ideal_tier = "fast_exec" if (resolved and turns <= 10) else "structured_eng"
            elif swe_diff == "15 min - 1 hour":
                ideal_tier = "structured_eng" if resolved else "deep_algo"
            else:
                ideal_tier = "deep_algo"
            records.append(
                {
                    "task": "decision:routing",
                    "source": f"swebench_verified_50_v44/{iid}",
                    "options": ["fast_exec", "structured_eng", "deep_algo"],
                    "label": ideal_tier,
                    "state": f"difficulty: {fh2_diff} ({swe_diff})\ncategory: swe_repo ({repo})\ninstruction:\n{prob_digest[:1600]}",
                    "question": "Select the optimal Qwen4-35B-A3B execution tier for this coding task:",
                }
            )
            counts_by_task["decision:routing"] = counts_by_task.get("decision:routing", 0) + 1

            # B) Drift watchdog + verification samples from EVERY real SWE-bench ticket!
            for tk in tickets:
                rq = tk["req"]
                phase = tk["phase"]
                resp_txt = tk["resp"]
                tried = str(rq.get("tried_so_far") or "")
                t_turn = int(rq.get("turn") or turns or 10)
                max_t = 16 if fh2_diff == "hard" else (15 if fh2_diff == "medium" else 12)
                tr = t_turn / max(1, max_t)
                is_pass_verdict = resp_txt.upper().startswith("GOLDFISH_PASS")
                has_diff = ("Current git diff (0 chars)" not in str(rq.get("error_or_snippet") or "")) and (patch_bytes > 0 or "diff --git" in str(rq.get("error_or_snippet") or ""))
                err_n = len(re.findall(r"exit_code=[1-9]|Traceback|ERROR|FAILED", tried))

                # Drift watchdog label grounded in real outcome + Goldfish verdict
                if phase == "builder":
                    w_label = "wake_freehand_drift"
                elif is_pass_verdict and f2p_ok:
                    w_label = "ready_for_signoff"
                elif not has_diff or (resp_txt and not is_pass_verdict):
                    w_label = "wake_freehand_drift"
                elif resolved:
                    w_label = "ready_for_signoff"
                else:
                    w_label = "wake_freehand_drift"

                records.append(
                    {
                        "task": "decision:drift_watchdog",
                        "source": f"swebench_verified_50_v44/{iid}/{phase}",
                        "options": ["healthy_progress", "wake_freehand_drift", "ready_for_signoff"],
                        "label": w_label,
                        "state": (
                            f"turn={t_turn}/{max_t} turn_ratio={tr:.2f} modified_count={1 if has_diff else 0} "
                            f"recent_errors={err_n} repeated_loop={str('identical' in tried.lower() or 'repeat=true' in str(rq.get('question','')).lower()).lower()} "
                            f"tests_green={str(is_pass_verdict and f2p_ok).lower()}\n"
                            f"problem_digest:\n{prob_digest[:500]}\n\n"
                            f"recent_actions:\n{tried[-600:]}\n\n"
                            f"diff_summary:\n{patch_txt[:500] or '(no edits yet)'}"
                        ),
                        "question": "Passive FreeHand drift watchdog decision:",
                    }
                )
                counts_by_task["decision:drift_watchdog"] += 1

                # Verification sample for Goldfish tickets
                if phase == "goldfish":
                    v_label = "pass" if (is_pass_verdict and f2p_ok) else ("escalate" if not has_diff else "revise")
                    records.append(
                        {
                            "task": "decision:verification",
                            "source": f"swebench_verified_50_v44/{iid}/goldfish",
                            "options": ["pass", "revise", "escalate"],
                            "label": v_label,
                            "state": (
                                f"repo: {repo} ({iid})\n"
                                f"instruction:\n{prob_digest[:900]}\n\n"
                                f"diff:\n{patch_txt[:700] or '(empty diff)'}\n\n"
                                f"worker_tail:\n{tried[-500:]}"
                            ),
                            "question": "Does the implementation satisfy all public requirements and checks?",
                        }
                    )
                    counts_by_task["decision:verification"] = counts_by_task.get("decision:verification", 0) + 1

            # C) Add synthetic early-turn `healthy_progress` anchor for every clean-resolved SWE-bench repo
            #    so LFM3 stays calibrated and NEVER over-wakes FreeHand during healthy exploration!
            if resolved and patch_bytes > 0:
                records.append(
                    {
                        "task": "decision:drift_watchdog",
                        "source": f"swebench_verified_50_v44/{iid}/early_healthy",
                        "options": ["healthy_progress", "wake_freehand_drift", "ready_for_signoff"],
                        "label": "healthy_progress",
                        "state": (
                            f"turn=3/15 turn_ratio=0.20 modified_count=0 recent_errors=0 "
                            f"repeated_loop=false tests_green=false\n"
                            f"problem_digest:\n{prob_digest[:500]}\n\n"
                            f"recent_actions:\n- grep_search -> read_file -> run_cmd(repro)\n\n"
                            f"diff_summary:\n(exploring codebase on turn 3)"
                        ),
                        "question": "Passive FreeHand drift watchdog decision:",
                    }
                )
                counts_by_task["decision:drift_watchdog"] += 1

                records.append(
                    {
                        "task": "decision:drift_watchdog",
                        "source": f"swebench_verified_50_v44/{iid}/mid_healthy",
                        "options": ["healthy_progress", "wake_freehand_drift", "ready_for_signoff"],
                        "label": "healthy_progress",
                        "state": (
                            f"turn=6/15 turn_ratio=0.40 modified_count=1 recent_errors=0 "
                            f"repeated_loop=false tests_green=false\n"
                            f"problem_digest:\n{prob_digest[:500]}\n\n"
                            f"recent_actions:\n- read_file -> edit_file -> run_cmd(pytest targeted)\n\n"
                            f"diff_summary:\n{patch_txt[:500]}"
                        ),
                        "question": "Passive FreeHand drift watchdog decision:",
                    }
                )
                counts_by_task["decision:drift_watchdog"] += 1

    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "output_path": str(out_path),
        "total_records": len(records),
        "counts_by_task": counts_by_task,
        "sources_scanned": sources_scanned,
    }

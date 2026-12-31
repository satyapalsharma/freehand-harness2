"""Adaptive Task Complexity & Reasoning Router for FreeHand x Harness² (`fh2 v2`).

Classifies coding/terminal tasks strictly from public task specifications (zero test leakage)
to select the optimal `reasoning_effort`, token budget, and turn cap for `Qwen4-35B-A3B`:
  - `fast_exec`      : `reasoning_effort="off"`,  `max_tokens=4096`, `max_turns=10` (blazing ~28 tok/s)
  - `structured_eng` : `reasoning_effort="low"`,  `max_tokens=6144`, `max_turns=13` (concise edge-case check)
  - `deep_algo`      : `reasoning_effort="high"`, `max_tokens=8192`, `max_turns=15` (chain-of-thought math/algo)
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

DEEP_ALGO_PATTERNS: tuple[str, ...] = (
    r"\bcrypt[a-z]*\b",
    r"\bcipher\b",
    r"\blinear\s+attack\b",
    r"\bdifferential\b",
    r"\bsat\b",
    r"\bmax-?sat\b",
    r"\bcircuit\b",
    r"\bgate[s]?\b",
    r"\bboolean\b",
    r"\basync(?:io)?\b",
    r"\bconcurren[a-z]*\b",
    r"\bdeadlock\b",
    r"\bsemaphore\b",
    r"\blogit[s]?\b",
    r"\brelu\b",
    r"\beigen[a-z]*\b",
    r"\bmatrix\s+extract",
    r"\bpolyglot\b",
    r"\bquine\b",
    r"\bbytecode\b",
    r"\bcompiler\b",
    r"\binterpreter\b",
    r"\bnp-hard\b",
    r"\bbacktrack[a-z]*\b",
    r"\bdynamic\s+programming\b",
    r"\bpuzzle\b",
    r"\bsolver\b",
    r"\bprimer[s]?\b",
    r"\bdna\b",
    r"\bgibson\b",
    r"\bcurve[_\-\s]?fit\b",
    r"\blorentzian\b",
    r"\bgcode\b",
)

STRUCTURED_ENG_PATTERNS: tuple[str, ...] = (
    r"\bsqlite\b",
    r"\bwal\b",
    r"\bgit\b",
    r"\brebase\b",
    r"\bmerge\b",
    r"\bopenssl\b",
    r"\bx\.?509\b",
    r"\bcertificate\b",
    r"\bregex\b",
    r"\bregular\s+expression\b",
    r"\bparse[r]?\b",
    r"\bast\b",
    r"\bode\b",
    r"\brunge-?kutta\b",
    r"\bnumerical\b",
    r"\bchecksum\b",
    r"\bbinary\b",
    r"\bhex\b",
)


@dataclass(frozen=True)
class TaskProfile:
    tier: str  # "fast_exec" | "structured_eng" | "deep_algo"
    reasoning_effort: str  # initial Turn-1 effort: "off" | "low" | "medium" | "high"
    max_turns_chunk1: int
    max_turns_chunk2: int
    max_tokens: int
    rationale: str
    # Turn-level reasoning schedule (`fh2 v3` Plan-First-Then-Off):
    # Maps 1-based turn threshold -> (reasoning_effort, max_tokens).
    # Highest key <= current_turn wins.
    reasoning_schedule: dict[int, tuple[str, int]] | None = None
    # Phase-aware dual thinking quotas (`fh2 v4.3`): separate high-thinking budgets for
    # initial generation vs post-failure debugging, plus minimum reasoning floor!
    gen_high_turns: int = 0
    fix_high_turns: int = 0
    min_reasoning_effort: str = "off"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def route_task(
    instruction: str,
    *,
    difficulty: str = "medium",
    category: str = "general",
) -> TaskProfile:
    """Select turn-level reasoning & token budgets strictly from public task metadata (`fh2 v3`)."""
    diff = (difficulty or "medium").strip().lower()
    cat = (category or "general").strip().lower()
    text = f"{cat}\n{instruction}".lower()

    deep_hits = [pat for pat in DEEP_ALGO_PATTERNS if re.search(pat, text)]
    struct_hits = [pat for pat in STRUCTURED_ENG_PATTERNS if re.search(pat, text)]

    if diff == "hard" or cat in ("mathematics", "cryptography", "theory") or len(deep_hits) >= 2:
        return TaskProfile(
            tier="deep_algo",
            reasoning_effort="high",
            max_turns_chunk1=15,
            max_turns_chunk2=8,
            max_tokens=6144,
            rationale=f"diff={diff}, cat={cat}, deep_signals={len(deep_hits)} (Dual Gen/Fix High-Thinking)",
            reasoning_schedule={
                1: ("high", 2560),
                3: ("low", 4096),
                5: ("off", 4096),
            },
            gen_high_turns=4,
            fix_high_turns=3,
            min_reasoning_effort="low",
        )

    if len(deep_hits) == 1 and diff != "easy":
        return TaskProfile(
            tier="deep_algo",
            reasoning_effort="high",
            max_turns_chunk1=14,
            max_turns_chunk2=8,
            max_tokens=5120,
            rationale=f"medium task with algorithmic signal ({deep_hits[0]}) (Dual Gen/Fix High-Thinking)",
            reasoning_schedule={
                1: ("high", 2304),
                3: ("low", 4096),
                5: ("off", 4096),
            },
            gen_high_turns=3,
            fix_high_turns=2,
            min_reasoning_effort="low",
        )

    if diff == "easy" and not deep_hits and not struct_hits:
        return TaskProfile(
            tier="fast_exec",
            reasoning_effort="off",
            max_turns_chunk1=10,
            max_turns_chunk2=6,
            max_tokens=3072,
            rationale=f"diff=easy, clean direct execution ({cat})",
            reasoning_schedule={1: ("off", 3072)},
            gen_high_turns=0,
            fix_high_turns=0,
            min_reasoning_effort="off",
        )

    return TaskProfile(
        tier="structured_eng",
        reasoning_effort="low",
        max_turns_chunk1=13,
        max_turns_chunk2=7,
        max_tokens=4096,
        rationale=f"diff={diff}, cat={cat}, struct_signals={len(struct_hits)} (Dual Gen/Fix)",
        reasoning_schedule={
            1: ("low", 2048),
            3: ("off", 4096),
        },
        gen_high_turns=0,
        fix_high_turns=2,
        min_reasoning_effort="off",
    )

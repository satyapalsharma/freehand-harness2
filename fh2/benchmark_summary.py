"""Verified FreeHand x Harness² (`fh2`) Benchmark Summary & Optional Local Run Loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BENCHMARK_SUMMARY: dict[str, Any] = {
    "headline": {
        "swebench_verified_100": {
            "total": 100,
            "resolved_raw": 71,
            "resolved_raw_pct": 71.0,
            "resolved_clean_env": 74,
            "resolved_clean_env_pct": 74.0,
            "empty_patches": 0,
            "frontier_tokens_saved_pct": 85.71,
        },
        "swebench_unseen_50_v52": {
            "total": 50,
            "resolved_raw": 36,
            "resolved_raw_pct": 72.0,
            "resolved_clean_env": 39,
            "resolved_clean_env_pct": 78.0,
            "avg_wall_s": 290.1,
            "median_wall_s": 191.4,
            "frontier_tokens_saved_pct": 85.71,
            "by_difficulty": {
                "easy": {"raw": "15/19 (78.9%)", "clean": "16/19 (84.2%)"},
                "medium": {"raw": "18/26 (69.2%)", "clean": "20/26 (76.9%)"},
                "hard": {"raw": "3/5 (60.0%)", "clean": "3/5 (60.0%)"},
            },
        },
        "swebench_orig_50_v51": {
            "total": 50,
            "resolved_raw": 35,
            "resolved_raw_pct": 70.0,
            "frontier_tokens_saved_pct": 85.15,
        },
        "terminal_bench_50": {
            "total": 50,
            "baseline_v1_pct": 72.0,
            "evolved_v44_pct": 94.0,
            "gain_pp": 22.0,
        },
    },
    "version_progression": [
        {
            "version": "fh2 v1.0",
            "suite": "Terminal-Bench 50",
            "architecture": "Seed Harness² c1..c8 + Qwen4-35B-A3B (IQ4_XS)",
            "score": "36/50 (72.0%)",
            "frontier_saved": "100.0%",
            "notes": "Baseline local worker before quorum evolution",
        },
        {
            "version": "fh2 v2.1",
            "suite": "Terminal-Bench 50",
            "architecture": ">3-Vote Quorum Evolution + Plan-First-Then-Off Thinking",
            "score": "42/50 (84.0%)",
            "frontier_saved": "96.4%",
            "notes": "Thinking-exhaustion guard + AST PostToolUse + deliverable gate",
        },
        {
            "version": "fh2 v4.4",
            "suite": "Terminal-Bench 50",
            "architecture": "Typed Andorra Graph + LFM3-1.7B System-1 + Dual Gen/Fix Quotas",
            "score": "47/50 (94.0%)",
            "frontier_saved": "94.8%",
            "notes": "+22.0 pp over v1 baseline on 50 multi-file engineering tasks",
        },
        {
            "version": "fh2 v5.1",
            "suite": "SWE-bench Verified (Orig-50)",
            "architecture": "Microsoft FreeHand Minimal Loop + Passive LFM3 Watchdog + Harness²",
            "score": "35/50 (70.0%)",
            "frontier_saved": "85.15%",
            "notes": "Up from 54.0% solo worker (+16.0 pp gain in Podman eval)",
        },
        {
            "version": "fh2 v5.2",
            "suite": "SWE-bench Verified (Unseen-50)",
            "architecture": "Stateless 500-tok Drift Wakeups + Precision Watchdog + Early-Exit",
            "score": "36/50 RAW (72.0%) / 39/50 Clean (78.0%)",
            "frontier_saved": "85.71%",
            "notes": "0% repo-instance overlap; 60.0% Hard tasks solved; 191.4s median wall",
        },
    ],
}


def load_benchmark_overview(repo_root: Path | None = None) -> dict[str, Any]:
    """Return verified benchmark summary plus any local JSONL rows found under `benchmarks/`."""
    data = json.loads(json.dumps(BENCHMARK_SUMMARY))
    recent_instances: list[dict[str, Any]] = []
    if repo_root is not None:
        candidates = [
            repo_root / "benchmarks" / "swebench_v52_unseen_50" / "results.jsonl",
            repo_root / "benchmarks" / "swebench_v51_freehand_35_50" / "results.jsonl",
        ]
        for path in candidates:
            if not path.is_file():
                continue
            suite_tag = path.parent.name
            try:
                for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    recent_instances.append(
                        {
                            "suite": suite_tag,
                            "instance_id": row.get("instance_id") or row.get("task_id") or "",
                            "repo": row.get("repo") or "",
                            "difficulty": row.get("difficulty") or "medium",
                            "resolved": bool(row.get("resolved", row.get("ok", False))),
                            "wall_s": round(float(row.get("wall_s") or 0.0), 1),
                            "frontier_saved_pct": float(
                                (row.get("meter") or {}).get(
                                    "frontier_tokens_saved_pct",
                                    row.get("frontier_tokens_saved_pct", 0.0),
                                )
                                or 0.0
                            ),
                        }
                    )
            except Exception:  # noqa: BLE001
                continue
    data["local_instances_count"] = len(recent_instances)
    data["local_instances"] = recent_instances[:120]
    return data

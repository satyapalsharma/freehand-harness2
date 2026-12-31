#!/usr/bin/env python3
"""fh2 v5 SWE-bench Verified Runner: True Microsoft FreeHand Low-Interference Orchestrator
+ Local LFM3-1.7B v2 Passive Drift Watchdog + Google Harness² Qwen4-35B-A3B + Podman v2 Evaluator.

Usage (Option A — Antigravity Carbon FreeHand Bridge):
  python3 -u benchmarks/run_swebench_v5_freehand.py \
    --start 34 --end 50 \
    --runs-dir benchmarks/swebench_v5_freehand_35_50 \
    --queue-dir .fh2/freehand_queue_swe \
    --system1-url http://127.0.0.1:18081/v1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "benchmarks"))

import run_swebench_verified_50 as swe_base  # noqa: E402
from fh2.freehand_orchestrator import (  # noqa: E402
    CarbonBridgeFreeHandBackend,
    FreeHandOrchestrator,
    OpenAICompatibleFreeHandBackend,
)
from fh2.quorum import QuorumStore  # noqa: E402
from fh2.qwen_worker import OpenAICompatibleQwenBackend, QwenCodingWorker  # noqa: E402
from fh2.system_one import SystemOneEngine  # noqa: E402
from fh2.tunnel import TunnelConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="fh2 v5 FreeHand x Harness² SWE-bench Verified Runner")
    ap.add_argument("--state-dir", default=".fh2")
    ap.add_argument("--runs-dir", default="benchmarks/swebench_v5_freehand")
    ap.add_argument("--backend", default="carbon-bridge", choices=("carbon-bridge", "openai-compat"))
    ap.add_argument("--queue-dir", default=".fh2/freehand_queue_swe")
    ap.add_argument("--poll-timeout", type=float, default=240.0)
    ap.add_argument("--api-base", default="")
    ap.add_argument("--api-key-env", default="GEMINI_API_KEY")
    ap.add_argument("--frontier-model", default="gemini-4-carbon")
    ap.add_argument("--system1-url", default="http://127.0.0.1:18081/v1")
    ap.add_argument("--system1-model", default="lfm3-1.7b")
    ap.add_argument("--max-orchestrator-turns", type=int, default=10)
    ap.add_argument("--split", default="orig50", choices=("orig50", "unseen50"))
    ap.add_argument("--start", type=int, default=34)
    ap.add_argument("--end", type=int, default=50)
    args = ap.parse_args()

    all_rows = json.loads(swe_base.DATASET_CACHE.read_text(encoding="utf-8"))
    selected = (
        swe_base.select_unseen_stratified_50(all_rows)
        if args.split == "unseen50"
        else swe_base.select_stratified_50(all_rows)
    )
    state_dir = (PROJECT_ROOT / args.state_dir).resolve()
    runs_dir = (PROJECT_ROOT / args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    results_file = runs_dir / "results.jsonl"

    completed: set[str] = set()
    if results_file.is_file():
        for ln in results_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                completed.add(json.loads(ln)["instance_id"])

    store = QuorumStore(state_dir)
    tcfg = TunnelConfig.load(state_dir)
    worker = QwenCodingWorker(OpenAICompatibleQwenBackend(tcfg), store.active_harness_dir)
    sys1 = SystemOneEngine.from_url(args.system1_url or None, mode="auto", model=args.system1_model)

    if args.backend == "carbon-bridge":
        f_backend: Any = CarbonBridgeFreeHandBackend(
            queue_dir=(PROJECT_ROOT / args.queue_dir).resolve(),
            poll_timeout_s=args.poll_timeout,
        )
    else:
        f_backend = OpenAICompatibleFreeHandBackend(
            args.api_base or "https://generativelanguage.googleapis.com/v1beta/openai",
            model=args.frontier_model,
            api_key_env=args.api_key_env,
        )

    print(f"=== fh2 v5 FREEHAND x HARNESS² SWE-BENCH RUNNER [{args.start+1}..{args.end}] ===", flush=True)
    print(f"    Frontier: {f_backend.provider_name} | Qwen4: {tcfg.api_base} | LFM3: {args.system1_url}", flush=True)

    for idx in range(args.start, min(args.end, len(selected))):
        row = selected[idx]
        iid = row["instance_id"]
        if iid in completed:
            print(f"[{idx+1:2d}/50] SKIP (already recorded) {iid}", flush=True)
            continue

        repo = row["repo"]
        swe_diff = row.get("difficulty") or "15 min - 1 hour"
        fh2_diff = swe_base.DIFF_MAP.get(swe_diff, "medium")
        inst_dir = runs_dir / iid
        work_testbed = inst_dir / "testbed"
        t0 = time.perf_counter()

        cname, image = swe_base.start_repo_container(row, work_testbed)
        try:
            def _podman_cmd(cmd: str, _wd: Path, timeout_s: int) -> tuple[int, str]:
                return swe_base.podman_run_in_container(cname, cmd, timeout_s=timeout_s)

            orch = FreeHandOrchestrator(
                frontier_backend=f_backend,
                worker=worker,
                system_one=sys1,
                quorum_store=store,
                state_dir=state_dir,
                max_orchestrator_turns=args.max_orchestrator_turns,
                bash_runner=_podman_cmd,
            )
            ps_text = str(row["problem_statement"] or "").strip()
            # fh2 v5.2: Deduplicate SWE-bench problem statements that repeat verbatim back-to-back
            if len(ps_text) > 200:
                mid = len(ps_text) // 2
                head_sig = ps_text[:120]
                dup_pos = ps_text.find(head_sig, max(120, mid - 250))
                if dup_pos != -1 and ps_text[:dup_pos].strip() == ps_text[dup_pos : dup_pos + len(ps_text[:dup_pos].strip())].strip():
                    ps_text = ps_text[:dup_pos].strip()
            if len(ps_text) > 5500:
                ps_text = ps_text[:3500] + "\n...[middle log truncated for compact FreeHand context]...\n" + ps_text[-1600:]
            task_prompt = (
                f"Fix real GitHub issue `{iid}` in `{repo}` (difficulty: {swe_diff}).\n"
                "All bash commands execute inside an isolated Python 3.10 Podman container at `/testbed`.\n"
                "Edit ONLY source files (do NOT modify existing tests unless creating temporary repro outside git).\n\n"
                f"## Problem Statement\n{ps_text}"
            )
            fh_res = orch.run(
                task=task_prompt,
                workdir=work_testbed,
                difficulty=fh2_diff,
                category="software-engineering",
                chunk_max_wall_s=660.0 if fh2_diff == "hard" else 540.0,
            )
            resolved, model_patch, eval_tail = swe_base.evaluate_in_container(cname, work_testbed, row)
            (inst_dir / "model.patch").write_text(model_patch, encoding="utf-8")
            (inst_dir / "eval_tail.txt").write_text(eval_tail, encoding="utf-8")
            (inst_dir / "freehand_result.json").write_text(json.dumps(fh_res.to_dict(), indent=2) + "\n", encoding="utf-8")

            m = fh_res.meter
            rec = {
                "index": idx + 1,
                "instance_id": iid,
                "repo": repo,
                "swe_difficulty": swe_diff,
                "resolved": resolved,
                "wall_s": round(time.perf_counter() - t0, 1),
                "frontier_turns": m["turns"],
                "frontier_total_tokens": m["frontier_total_tokens"],
                "qwen_total_tokens": m["qwen_total_tokens"],
                "lfm3_total_tokens": m["lfm3_total_tokens"],
                "frontier_tokens_saved_pct": m["frontier_tokens_saved_pct"],
                "chunks_dispatched": m["chunks_dispatched"],
                "drift_wakeups": m["drift_wakeups"],
                "steers_sent": m["steers_sent"],
                "votes_cast": m["votes_cast"],
                "patch_bytes": len(model_patch),
                "session_dir": fh_res.session_dir,
            }
            with results_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            status = "RESOLVED" if resolved else "FAIL"
            print(
                f"[{idx+1:2d}/50] {status:8s} | {iid:34s} | Qwen={m['qwen_total_tokens']:6,} | "
                f"FH={m['frontier_total_tokens']:5,} ({m['frontier_tokens_saved_pct']:.1f}% saved) | "
                f"wakes={m['drift_wakeups']} | {rec['wall_s']:.1f}s",
                flush=True,
            )
        finally:
            swe_base.cleanup_repo_container(cname, image)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""fh2 v4.3 Failed/Regressed Task Runner with:
  1. Fine-tuned Local `LFM3-1.7B` System-1 (`routing`, `bounds`, `verification`, `consult_gate`)
  2. Phase-Aware Dual Generate/Fix High-Thinking Quotas (`gen_high_turns` + `fix_high_turns` + `min_reasoning_effort`)
  3. Live Antigravity Carbon `consult_frontier` Bridge (`.fh2/consult_queue/req_<id>.json` <-> `resp_<id>.json`)
  4. Exact 3-Tier Token Accounting (`Qwen4` + `LFM3` + `Frontier Carbon`) vs `v4.1` and Colab Baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_EXTRA_PATHS = [
    "/Users/satyapalsharma/.nvm/versions/node/v24.12.0/bin",
    "/usr/local/bin",
    "/opt/homebrew/bin",
]
os.environ["PATH"] = ":".join(
    [p for p in _EXTRA_PATHS if os.path.isdir(p)] + [os.environ.get("PATH", "")]
)
os.environ["GIT_TERMINAL_PROMPT"] = "0"

from benchmarks.run_full_50_v4 import (
    _summarize_deliverables_for_goldfish,
    load_all_plans,
    load_colab_baseline,
)
from benchmarks.run_tbench_25 import stage_clean_workspace
from benchmarks.run_tbench_v3_25 import build_review_packet, grade_dir_blind
from fh2.critic import audit_workspace_blind, extract_deliverable_candidates
from fh2.frontier_consult import CarbonFileBridgeConsultant, make_consult_request
from fh2.quorum import QuorumStore
from fh2.qwen_worker import CodingChunk, OpenAICompatibleQwenBackend, QwenCodingWorker
from fh2.system_one import SystemOneEngine
from fh2.tunnel import TunnelConfig

TB_ROOT = PROJECT_ROOT / "vendor" / "terminal-bench" / "original-tasks"

# High-signal failed & regressed suite: all 6 v4.1 regressions + 4 tough medium/hard failures
DEFAULT_FAILED_10: list[str] = [
    "db-wal-recovery",
    "organization-json-generator",
    "huarong-dao-solver",
    "schemelike-metacircular-eval",
    "sparql-university",
    "stable-parallel-kmeans",
    "git-leak-recovery",
    "regex-log",
    "cancel-async-tasks",
    "dna-assembly",
]


def load_v41_results() -> dict[str, dict[str, Any]]:
    p = PROJECT_ROOT / "benchmarks" / "full_50_v4_colab" / "results.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if p.is_file():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                out[r["task_id"]] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", default=".fh2")
    ap.add_argument("--runs-dir", default="benchmarks/failed_v43_consult_colab")
    ap.add_argument("--system1-url", default="http://127.0.0.1:18081/v1")
    ap.add_argument("--system1-model", default="lfm3-1.7b")
    ap.add_argument("--consult-queue", default=".fh2/consult_queue")
    ap.add_argument("--consult-timeout", type=float, default=180.0)
    ap.add_argument("--tasks", default="", help="Comma-separated task IDs (default: 10 failed/regressed tasks)")
    ap.add_argument("--all-v41-failed", action="store_true", help="Run all tasks that failed in v4.1")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    state_dir = (PROJECT_ROOT / args.state_dir).resolve()
    runs_dir = (PROJECT_ROOT / args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    results_file = runs_dir / "results.jsonl"

    v41 = load_v41_results()
    baseline = load_colab_baseline()
    all_plans = load_all_plans()

    if args.tasks:
        selected = [t.strip() for t in args.tasks.split(",") if t.strip()]
    elif args.all_v41_failed:
        selected = [tid for tid, r in v41.items() if not r.get("passed")]
    else:
        selected = list(DEFAULT_FAILED_10)

    completed: dict[str, dict[str, Any]] = {}
    if results_file.is_file() and not args.force:
        for ln in results_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                completed[rec["task_id"]] = rec

    store = QuorumStore(state_dir)
    tcfg = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg, timeout=180.0)
    sys1 = SystemOneEngine.from_url(
        args.system1_url or None,
        model=args.system1_model,
        confidence_threshold=0.72,
        null_threshold=0.35,
    )
    consultant = CarbonFileBridgeConsultant(
        queue_dir=(PROJECT_ROOT / args.consult_queue).resolve(),
        poll_timeout_s=args.consult_timeout,
        poll_interval_s=0.5,
    )

    print(
        f"=== fh2 v4.3 FAILED-TASK A/B (LoRA LFM3 + Dual Gen/Fix High-Thinking + Carbon consult_frontier) ===\n"
        f"    Tasks: {len(selected)} | Active Harness: v{store.current_version()} | Worker: {tcfg.api_base}\n"
        f"    Consult Queue: {consultant.queue_dir} (poll_timeout={args.consult_timeout:.0f}s)",
        flush=True,
    )

    for idx, task_name in enumerate(selected, 1):
        if task_name in completed and not args.force:
            prev = completed[task_name]
            print(f"[{idx:2d}/{len(selected)}] SKIP (cached {'PASS' if prev['passed'] else 'FAIL'}) {task_name}", flush=True)
            continue

        tdir = TB_ROOT / task_name
        meta = yaml.safe_load((tdir / "task.yaml").read_text(encoding="utf-8"))
        difficulty = str(meta.get("difficulty") or "medium")
        category = str(meta.get("category") or "general")
        raw_instr = str(meta.get("instruction") or "").strip()

        task_run_dir = runs_dir / task_name
        app_dir = task_run_dir / "app"
        stage_clean_workspace(tdir, app_dir)

        mapped_instr = raw_instr.replace("/app", str(app_dir))
        initial_files_set = {
            str(p.relative_to(app_dir))
            for p in app_dir.rglob("*")
            if p.is_file() and ".git" not in p.parts
        }
        initial_listing = sorted(initial_files_set)[:25]
        s1_before = sys1.snapshot_usage()
        t0 = time.perf_counter()

        routing = sys1.decide_routing(
            raw_instr,
            difficulty=difficulty,
            category=category,
            initial_files=initial_listing,
        )
        expected_paths = extract_deliverable_candidates(mapped_instr, app_dir, initial_files=initial_files_set)
        max_consults = 2 if routing.tier == "deep_algo" else (1 if routing.tier == "structured_eng" else 0)

        plan_section = ""
        if task_name in all_plans:
            plan_section = (
                f"\n\n## Elephant Spec Blueprint (Frontier Architect)\n"
                f"{all_plans[task_name].replace('/app', str(app_dir))}"
            )

        orch_instruction = (
            f"Working directory (`{app_dir}`): files = {initial_listing or ['(empty)']}.\n\n"
            f"## Official Task Specification\n{mapped_instr}"
            f"{plan_section}\n\n"
            f"## fh2 v4.3 Execution Contract\n"
            f"1. Turn 1: inspect existing files concisely. Turn 2-4: design & implement a clean, complete solution.\n"
            f"2. Compile any temporary test binaries in `/tmp/` only (keep `{app_dir}` clean).\n"
            f"3. Run an independent `run_cmd` verification check covering edge cases, exact schemas, and performance.\n"
            f"4. If you hit a genuine algorithmic, math, or debugging wall AFTER local testing, call `consult_frontier` "
            f"with your exact failing error/snippet and what you tried (budget: {max_consults})."
        )

        worker = QwenCodingWorker(backend, store.active_harness_dir)
        c1 = CodingChunk(
            chunk_id=f"v43-{task_name}-builder",
            title=f"fh2 v4.3 Builder: {task_name} ({difficulty}/{routing.tier})",
            instruction=orch_instruction,
            workdir=str(app_dir),
            max_turns=routing.max_turns,
            reasoning_effort=routing.reasoning_effort,
            expected_files=[str(p) for p in expected_paths],
            require_verify_run=True,
            max_tokens=routing.max_tokens,
            max_wall_s=420.0,
            reasoning_schedule=routing.reasoning_schedule,
            context_compact_tokens=8500,
            allowed_tools=routing.allowed_tools,
            read_only=False,
            system_one=sys1,
            frontier_consultant=consultant if max_consults > 0 else None,
            max_frontier_consults=max_consults,
            gen_high_turns=routing.gen_high_turns,
            fix_high_turns=routing.fix_high_turns,
            min_reasoning_effort=routing.min_reasoning_effort,
        )
        print(
            f"[{idx:2d}/{len(selected)}] START {task_name} ({difficulty}/{routing.tier}, "
            f"gen_high={routing.gen_high_turns}, fix_high={routing.fix_high_turns}, min_eff={routing.min_reasoning_effort}, "
            f"consult_budget={max_consults})",
            flush=True,
        )
        r1 = worker.execute_chunk(c1)

        if r1.tool_calls == 0 and r1.error and any(
            tok in r1.error for tok in ("HTTP Error 530", "HTTP Error 502", "URLError", "nodename")
        ):
            print(f"[ABORT] Tunnel unreachable at {task_name}: {r1.error}", flush=True)
            return 2

        q_ptok = r1.prompt_tokens
        q_ctok = r1.completion_tokens
        q_think = r1.think_chars
        f_calls = r1.frontier_consults
        f_ptok = r1.frontier_prompt_tokens
        f_ctok = r1.frontier_completion_tokens
        total_turns = r1.turns
        total_tools = r1.tool_calls
        gen_h_used = r1.gen_high_turns_used
        fix_h_used = r1.fix_high_turns_used
        last_traj = r1.trajectory
        last_summary = r1.summary
        all_modified = list(r1.modified_files)

        hit_max = "max_turns" in (r1.error or "") or "max_wall_s" in (r1.error or "")
        audit = audit_workspace_blind(
            app_dir=app_dir,
            expected_deliverables=expected_paths,
            initial_files=initial_files_set,
            trajectory=r1.trajectory,
            turns=r1.turns,
            difficulty=difficulty,
            hit_max_turns=hit_max,
        )
        deliv_snapshot = _summarize_deliverables_for_goldfish(app_dir, expected_paths, all_modified)
        goldfish_findings = list(audit.findings)

        # Harness-Triggered Post-Builder Carbon Auto-Consult (`fh2 v4.3`):
        # Run fine-tuned LFM3 [verification]; if defects found OR Medium/Hard builder finished with 0 consults,
        # proactively ask Antigravity Carbon for ONE stateless Goldfish fresh-eyes code review (zero test leakage!).
        vdec = sys1.decide_verification(
            instruction=mapped_instr[:1000],
            deliverable_summary=deliv_snapshot[:1000],
            verify_output=r1.verify_output[:600],
            audit_findings=goldfish_findings,
            revision_count=0,
            max_revisions=1,
        )
        carbon_review_advice = ""
        if max_consults > f_calls and (goldfish_findings or vdec.choice in ("revise", "escalate") or difficulty in ("medium", "hard")):
            creq = make_consult_request(
                chunk_id=f"v43-{task_name}-goldfish-carbon",
                question=(
                    f"STATELESS GOLDFISH REVIEW for `{task_name}` ({difficulty}/{routing.tier}). "
                    f"LFM3 [verification]={vdec.choice} ({vdec.confidence:.2f}). "
                    "Inspect ONLY the task spec vs the actual deliverables on disk. "
                    "Reply either `GOLDFISH_PASS` if everything cleanly meets spec, OR list the exact concrete bugs "
                    "and surgical fixes needed (<=250 words)."
                ),
                error_or_snippet=(
                    f"## Task Spec\n{mapped_instr[:1800]}\n\n"
                    f"## Audit Findings\n{goldfish_findings or '(none)'}\n\n"
                    f"## Actual Files on Disk\n{deliv_snapshot[:2500]}"
                ),
                tried_so_far=f"Builder finished in {r1.turns} turns, modified={all_modified}, last_traj_tail:\n{r1.trajectory[-1000:]}",
                workdir=str(app_dir),
                turn=r1.turns,
            )
            print(f"    [CARBON AUTO-CONSULT] Waiting for Antigravity Carbon review on `{task_name}` (req_{creq.request_id}.json)...", flush=True)
            cresp = consultant.consult(creq)
            if cresp.ok:
                f_calls += 1
                f_ptok += int(cresp.prompt_tokens)
                f_ctok += int(cresp.completion_tokens)
                if "GOLDFISH_PASS" not in cresp.advice.upper():
                    carbon_review_advice = cresp.advice
                    goldfish_findings.append(f"Antigravity Carbon Goldfish Review:\n{cresp.advice}")

        # Bounded revision chunk if blind audit, escalation, or Carbon Goldfish flagged concrete issues
        used_rev = False
        if goldfish_findings or r1.escalate_requested or carbon_review_advice:
            used_rev = True
            worker2 = QwenCodingWorker(backend, store.active_harness_dir)
            fb = "\n".join(f"- {f}" for f in goldfish_findings) or "- Previous attempt escalated; fix root cause cleanly."
            c2 = CodingChunk(
                chunk_id=f"v43-{task_name}-fix",
                title=f"fh2 v4.3 Fix: {task_name}",
                instruction=(
                    f"Fix ONLY the concrete defects below in `{app_dir}`:\n{fb}\n\n"
                    f"Task Spec:\n{mapped_instr[:1800]}\n\n"
                    f"Verify with `run_cmd` before finishing."
                ),
                workdir=str(app_dir),
                max_turns=6,
                reasoning_effort=routing.min_reasoning_effort,
                expected_files=[str(p) for p in expected_paths],
                require_verify_run=True,
                max_tokens=4096,
                max_wall_s=180.0,
                context_compact_tokens=8500,
                allowed_tools=["read_file", "edit_file", "write_file", "run_cmd", "update_todos"],
                read_only=False,
                system_one=sys1,
                frontier_consultant=consultant if max_consults > f_calls else None,
                max_frontier_consults=max(0, max_consults - f_calls),
                gen_high_turns=0,
                fix_high_turns=2 if routing.tier == "deep_algo" else 1,
                min_reasoning_effort=routing.min_reasoning_effort,
            )
            r2 = worker2.execute_chunk(c2)
            q_ptok += r2.prompt_tokens
            q_ctok += r2.completion_tokens
            q_think += r2.think_chars
            f_calls += r2.frontier_consults
            f_ptok += r2.frontier_prompt_tokens
            f_ctok += r2.frontier_completion_tokens
            total_turns += r2.turns
            total_tools += r2.tool_calls
            fix_h_used += r2.fix_high_turns_used
            last_traj = r2.trajectory
            last_summary = r2.summary

        wall_s = round(time.perf_counter() - t0, 1)
        s1_after = sys1.snapshot_usage()
        s1_tot = (s1_after["prompt_tokens"] - s1_before["prompt_tokens"]) + (
            s1_after["completion_tokens"] - s1_before["completion_tokens"]
        )
        q_tot = q_ptok + q_ctok
        f_tot = f_ptok + f_ctok

        passed, tail = grade_dir_blind(tdir, task_run_dir, app_dir, "v43")
        v41_r = v41.get(task_name) or {}
        base_r = baseline.get(task_name) or {}

        rec = {
            "index": idx,
            "task_id": task_name,
            "difficulty": difficulty,
            "category": category,
            "router_tier": routing.tier,
            "passed": passed,
            "v41_passed": bool(v41_r.get("passed", False)),
            "baseline_passed": bool(base_r.get("passed", False)),
            "turns": total_turns,
            "tool_calls": total_tools,
            "gen_high_turns_used": gen_h_used,
            "fix_high_turns_used": fix_h_used,
            "used_revision": used_rev,
            "wall_s": wall_s,
            "qwen_total_tokens": q_tot,
            "qwen_prompt_tokens": q_ptok,
            "qwen_completion_tokens": q_ctok,
            "qwen_think_chars": q_think,
            "lfm3_total_tokens": s1_tot,
            "frontier_consults": f_calls,
            "frontier_prompt_tokens": f_ptok,
            "frontier_completion_tokens": f_ctok,
            "frontier_total_tokens": f_tot,
            "v41_qwen_tokens": int(v41_r.get("qwen_total_tokens") or 0),
            "baseline_qwen_tokens": int(base_r.get("total_tokens") or 0),
            "pytest_tail": tail[-400:],
        }
        completed[task_name] = rec
        with results_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        all_rows = list(completed.values())
        n_done = len(all_rows)
        n_pass = sum(1 for r in all_rows if r["passed"])
        n_v41 = sum(1 for r in all_rows if r["v41_passed"])
        n_base = sum(1 for r in all_rows if r["baseline_passed"])
        tot_f = sum(r["frontier_total_tokens"] for r in all_rows)
        tot_fc = sum(r["frontier_consults"] for r in all_rows)
        print(
            f"[{idx:2d}/{len(selected)}] {'PASS' if passed else 'FAIL'} (v4.1={'PASS' if rec['v41_passed'] else 'FAIL'}, base={'PASS' if rec['baseline_passed'] else 'FAIL'}) "
            f"| {task_name:30s} | genH={gen_h_used} fixH={fix_h_used} | consults={f_calls} ({f_tot} tok) "
            f"| Qwen={q_tot:,} tok | {wall_s:.1f}s\n"
            f"        CUM [{n_done}/{len(selected)}]: v4.3={n_pass}/{n_done} vs v4.1={n_v41}/{n_done} vs base={n_base}/{n_done} "
            f"| Total Frontier Consults={tot_fc} ({tot_f:,} tok)",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

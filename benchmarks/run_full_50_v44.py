#!/usr/bin/env python3
"""Full 50-Project Official Terminal-Bench Runner (`fh2 v4.4`):
  - Fine-Tuned Local `lfm3_fh2_q4km.gguf` System-1 (`routing`, `bounds`, `verification`, `consult_gate`)
  - Safe Difficulty Floors (`medium -> >= structured_eng`, `hard -> deep_algo`)
  - Phase-Aware Dual Generate/Fix High-Thinking Quotas (`gen_high_turns` + `fix_high_turns` + `min_eff=low`)
  - Tighter Sliding-Window Prompt Compaction (`context_compact_tokens=6000`) + Stale-Error Reset
  - Selective Harness-Triggered Antigravity Carbon Auto-Consult (fires ONLY on real stalls or LFM3/audit revise!)
  - Full 3-Tier Token Accounting (`Qwen4` + `LFM3` + `Carbon`) vs Colab Baseline (`21/50`, `3.59M` tok) & `v4.1` (`17/50`).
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
    FULL_50_TASKS,
    _summarize_deliverables_for_goldfish,
    load_all_plans,
    load_colab_baseline,
)
from benchmarks.run_tbench_25 import stage_clean_workspace
from benchmarks.run_tbench_v3_25 import build_review_packet, grade_dir_blind
from fh2.critic import audit_workspace_blind, critic_cast_v2_votes, extract_deliverable_candidates
from fh2.frontier_consult import CarbonFileBridgeConsultant, make_consult_request
from fh2.quorum import QuorumStore
from fh2.qwen_worker import CodingChunk, OpenAICompatibleQwenBackend, QwenCodingWorker
from fh2.system_one import SystemOneEngine
from fh2.tunnel import TunnelConfig

TB_ROOT = PROJECT_ROOT / "vendor" / "terminal-bench" / "original-tasks"


def load_v41_map() -> dict[str, dict[str, Any]]:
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
    ap.add_argument("--runs-dir", default="benchmarks/full_50_v44_colab")
    ap.add_argument("--system1-url", default="http://127.0.0.1:18081/v1")
    ap.add_argument("--system1-model", default="lfm3-1.7b")
    ap.add_argument("--consult-queue", default=".fh2/consult_queue")
    ap.add_argument("--consult-timeout", type=float, default=240.0)
    ap.add_argument("--no-carbon-consult", action="store_true", help="Disable live Carbon consult bridge")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=50)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    assert len(FULL_50_TASKS) == 50

    state_dir = (PROJECT_ROOT / args.state_dir).resolve()
    runs_dir = (PROJECT_ROOT / args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    results_file = runs_dir / "results.jsonl"

    completed: dict[str, dict[str, Any]] = {}
    if results_file.is_file() and not args.force:
        for ln in results_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                completed[rec["task_id"]] = rec

    all_plans = load_all_plans()
    baseline = load_colab_baseline()
    v41 = load_v41_map()
    store = QuorumStore(state_dir)
    tcfg = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg, timeout=180.0)
    sys1 = SystemOneEngine.from_url(
        args.system1_url or None,
        model=args.system1_model,
        confidence_threshold=0.72,
        null_threshold=0.35,
    )
    consultant = (
        None
        if args.no_carbon_consult
        else CarbonFileBridgeConsultant(
            queue_dir=(PROJECT_ROOT / args.consult_queue).resolve(),
            poll_timeout_s=args.consult_timeout,
            poll_interval_s=0.5,
        )
    )

    selected = FULL_50_TASKS[args.start : args.end]
    print(
        f"=== FULL 50-PROJECT OFFICIAL TERMINAL-BENCH (`fh2 v4.4` LoRA LFM3 + Dual Gen/Fix + Selective Carbon) ===\n"
        f"    Range: [{args.start+1}..{args.start+len(selected)}] | Active Harness: v{store.current_version()} "
        f"| Worker: {tcfg.api_base} | System-1: {args.system1_url} | Carbon Bridge: {consultant is not None}",
        flush=True,
    )

    for offset, task_name in enumerate(selected, start=args.start + 1):
        if task_name in completed and not args.force:
            prev = completed[task_name]
            print(f"[{offset:2d}/50] SKIP (cached {'PASS' if prev['passed'] else 'FAIL'}) {task_name}", flush=True)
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
        # Selective consult budget: 0 on Easy, 1 on structured_eng, 2 on deep_algo
        max_consults = 0 if consultant is None else (2 if routing.tier == "deep_algo" else (1 if routing.tier == "structured_eng" else 0))

        harness_start = f"v{store.current_version()}"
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
            f"## fh2 v4.4 Execution Contract\n"
            f"1. Turn 1: inspect existing files concisely. Turn 2-4: write complete working solution in `{app_dir}`.\n"
            f"2. Compile any scratch/test binaries in `/tmp/` only (keep `{app_dir}` clean, remove `__pycache__`).\n"
            f"3. Run an independent `run_cmd` verification check testing exact output paths, schemas, and edge cases before finishing."
        )

        worker = QwenCodingWorker(backend, store.active_harness_dir)
        c1 = CodingChunk(
            chunk_id=f"f50v44-{task_name}-builder",
            title=f"fh2 v4.4 Builder: {task_name} ({difficulty}/{routing.tier})",
            instruction=orch_instruction,
            workdir=str(app_dir),
            max_turns=routing.max_turns,
            reasoning_effort=routing.reasoning_effort,
            expected_files=[str(p) for p in expected_paths],
            require_verify_run=True,
            max_tokens=routing.max_tokens,
            max_wall_s=420.0,
            reasoning_schedule=routing.reasoning_schedule,
            context_compact_tokens=6000,
            allowed_tools=routing.allowed_tools,
            read_only=False,
            system_one=sys1,
            frontier_consultant=consultant if max_consults > 0 else None,
            max_frontier_consults=max_consults,
            auto_consult_on_stall=True,
            gen_high_turns=routing.gen_high_turns,
            fix_high_turns=routing.fix_high_turns,
            min_reasoning_effort=routing.min_reasoning_effort,
        )
        store.archive_chunk(c1, app_dir)
        r1 = worker.execute_chunk(c1)

        if r1.tool_calls == 0 and r1.error:
            rdec = sys1.decide_recovery(r1.error)
            if rdec.choice == "tunnel_down" or any(
                tok in r1.error for tok in ("HTTP Error 530", "HTTP Error 502", "URLError", "nodename")
            ):
                print(
                    f"\n[ABORT] Tunnel unreachable at [{offset:2d}/50] {task_name}: {r1.error}\n"
                    f"        {len(completed)} prior tasks cached in {results_file}.",
                    flush=True,
                )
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

        # Fine-tuned LFM3 [verification] gate
        vdec = sys1.decide_verification(
            instruction=mapped_instr[:1000],
            deliverable_summary=deliv_snapshot[:1000],
            verify_output=r1.verify_output[:600],
            audit_findings=goldfish_findings,
            revision_count=0,
            max_revisions=1,
        )

        # Selective Stateless Carbon Goldfish Review:
        # Fires ONLY on Medium/Hard tasks when deterministic audit OR fine-tuned LFM3 [verification]
        # signals revise/escalate (zero overhead on Easy or clean-passing builds!)
        carbon_review_advice = ""
        lfm3_flagged = (vdec.choice in ("revise", "escalate") and not vdec.deferred)
        if (
            consultant is not None
            and max_consults > f_calls
            and difficulty in ("medium", "hard")
            and (bool(goldfish_findings) or lfm3_flagged or r1.escalate_requested or hit_max)
        ):
            creq = make_consult_request(
                chunk_id=f"f50v44-{task_name}-goldfish",
                question=(
                    f"STATELESS GOLDFISH REVIEW for `{task_name}` ({difficulty}/{routing.tier}). "
                    f"LFM3 [verification]={vdec.choice} ({vdec.confidence:.2f}). "
                    "Inspect ONLY the task spec vs actual deliverables on disk (check key names, schemas, "
                    "edge cases, math/algo correctness, clean files). Reply `GOLDFISH_PASS` if clean, "
                    "OR list exact concrete bugs and surgical fixes (<=220 words)."
                ),
                error_or_snippet=(
                    f"## Task Spec\n{mapped_instr[:1800]}\n\n"
                    f"## Audit Findings\n{goldfish_findings or '(none)'}\n\n"
                    f"## Actual Files on Disk\n{deliv_snapshot[:2500]}"
                ),
                tried_so_far=f"Builder turns={r1.turns}, modified={all_modified}, tail:\n{r1.trajectory[-900:]}",
                workdir=str(app_dir),
                turn=r1.turns,
            )
            print(f"    [CARBON GOLDFISH] Waiting on `{task_name}` (req_{creq.request_id}.json)...", flush=True)
            cresp = consultant.consult(creq)
            if cresp.ok:
                f_calls += 1
                f_ptok += int(cresp.prompt_tokens)
                f_ctok += int(cresp.completion_tokens)
                if "GOLDFISH_PASS" not in cresp.advice.upper():
                    carbon_review_advice = cresp.advice
                    goldfish_findings.append(f"Antigravity Carbon Goldfish Review:\n{cresp.advice}")

        votes = critic_cast_v2_votes(
            store,
            task_name=f"f50v44-{task_name}",
            trajectory=r1.trajectory,
            audit=audit,
            hit_max_turns=hit_max,
            worker_backend=None,
        )
        evolved_to = [v["new_version"] for v in votes if v.get("merged") and v.get("new_version")]

        used_rev = False
        if goldfish_findings or r1.escalate_requested or carbon_review_advice:
            used_rev = True
            worker2 = QwenCodingWorker(backend, store.active_harness_dir)
            fb = "\n".join(f"- {f}" for f in goldfish_findings) or "- Fix any spec/test gaps cleanly."
            c2 = CodingChunk(
                chunk_id=f"f50v44-{task_name}-revise",
                title=f"fh2 v4.4 Fix: {task_name}",
                instruction=(
                    f"## Targeted Fix for `{task_name}`\n"
                    f"Fix ONLY the concrete defects below in `{app_dir}`:\n{fb}\n\n"
                    f"Task Spec:\n{mapped_instr[:1800]}\n\n"
                    f"Run `run_cmd` verification confirming outputs and clean workspace before finishing."
                ),
                workdir=str(app_dir),
                max_turns=6,
                reasoning_effort=routing.min_reasoning_effort,
                expected_files=[str(p) for p in expected_paths],
                require_verify_run=True,
                max_tokens=4096,
                max_wall_s=180.0,
                context_compact_tokens=6000,
                allowed_tools=["read_file", "edit_file", "write_file", "run_cmd", "update_todos"],
                read_only=False,
                system_one=sys1,
                frontier_consultant=consultant if max_consults > f_calls else None,
                max_frontier_consults=max(0, max_consults - f_calls),
                auto_consult_on_stall=True,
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
            for mf in r2.modified_files:
                if mf not in all_modified:
                    all_modified.append(mf)

        wall_s = round(time.perf_counter() - t0, 1)
        s1_after = sys1.snapshot_usage()
        s1_calls = s1_after["calls"] - s1_before["calls"]
        s1_ptok = s1_after["prompt_tokens"] - s1_before["prompt_tokens"]
        s1_ctok = s1_after["completion_tokens"] - s1_before["completion_tokens"]
        s1_tot = s1_ptok + s1_ctok
        q_tot = q_ptok + q_ctok
        f_tot = f_ptok + f_ctok

        post_audit = audit_workspace_blind(
            app_dir=app_dir,
            expected_deliverables=expected_paths,
            initial_files=initial_files_set,
            trajectory=last_traj,
            turns=total_turns,
            difficulty="easy",
            hit_max_turns=False,
        )
        pkt = build_review_packet(
            task_name=task_name,
            difficulty=difficulty,
            category=category,
            raw_instr=raw_instr,
            app_dir=app_dir,
            initial_files=initial_files_set,
            expected_paths=expected_paths,
            audit_dict=post_audit.to_dict(),
            trajectory=last_traj,
            summary=last_summary,
            turns=total_turns,
            wall_s=wall_s,
        )
        (task_run_dir / "review_packet.json").write_text(json.dumps(pkt, indent=2) + "\n", encoding="utf-8")

        passed, tail = grade_dir_blind(tdir, task_run_dir, app_dir, "f50v44")

        binfo = baseline.get(task_name) or {}
        v41_info = v41.get(task_name) or {}
        base_tot = int(binfo.get("total_tokens") or 0)
        base_pass = bool(binfo.get("passed"))
        v41_pass = bool(v41_info.get("passed"))
        tok_saved = (base_tot - q_tot) if base_tot > 0 else 0
        tok_saved_pct = round((tok_saved / base_tot) * 100.0, 1) if base_tot > 0 else 0.0

        rec = {
            "index": offset,
            "suite": "round1" if offset <= 25 else "round2",
            "task_id": task_name,
            "difficulty": difficulty,
            "category": category,
            "router_tier": routing.tier,
            "routing_lfm3_choice": routing.decision.choice,
            "routing_lfm3_conf": routing.decision.confidence,
            "verify_lfm3_choice": vdec.choice,
            "verify_lfm3_conf": vdec.confidence,
            "passed": passed,
            "baseline_passed": base_pass,
            "v41_passed": v41_pass,
            "turns": total_turns,
            "tool_calls": total_tools,
            "gen_high_turns_used": gen_h_used,
            "fix_high_turns_used": fix_h_used,
            "used_revision": used_rev,
            "wall_s": wall_s,
            "qwen_prompt_tokens": q_ptok,
            "qwen_completion_tokens": q_ctok,
            "qwen_total_tokens": q_tot,
            "qwen_think_chars": q_think,
            "lfm3_calls": s1_calls,
            "lfm3_total_tokens": s1_tot,
            "frontier_consults": f_calls,
            "frontier_prompt_tokens": f_ptok,
            "frontier_completion_tokens": f_ctok,
            "frontier_total_tokens": f_tot,
            "baseline_total_tokens": base_tot,
            "qwen_tokens_saved_vs_baseline": tok_saved,
            "qwen_tokens_saved_pct": tok_saved_pct,
            "harness_start": harness_start,
            "harness_end": f"v{store.current_version()}",
            "votes_cast": len(votes),
            "evolved_versions": evolved_to,
            "pytest_tail": tail[-400:],
        }
        completed[task_name] = rec
        with results_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        all_rows = list(completed.values())
        n_done = len(all_rows)
        n_pass = sum(1 for r in all_rows if r["passed"])
        n_base = sum(1 for r in all_rows if r["baseline_passed"])
        n_v41 = sum(1 for r in all_rows if r["v41_passed"])
        cum_q = sum(r["qwen_total_tokens"] for r in all_rows)
        cum_b = sum(r["baseline_total_tokens"] for r in all_rows)
        cum_l = sum(r["lfm3_total_tokens"] for r in all_rows)
        cum_f = sum(r["frontier_total_tokens"] for r in all_rows)
        cum_fc = sum(r["frontier_consults"] for r in all_rows)
        cum_pct = round(((cum_b - cum_q) / cum_b) * 100.0, 1) if cum_b else 0.0

        print(
            f"[{offset:2d}/50] {'PASS' if passed else 'FAIL':4s} (base={'PASS' if base_pass else 'FAIL'}, v4.1={'PASS' if v41_pass else 'FAIL'}) "
            f"| {task_name:32s} | {difficulty:6s}/{routing.tier:14s} | Qwen={q_tot:6,} ({tok_saved_pct:+5.1f}%) "
            f"| C={f_calls}({f_tot}t) | {wall_s:5.1f}s\n"
            f"        CUM [{n_done:2d}/50]: v4.4={n_pass}/{n_done} ({100*n_pass/n_done:.1f}%) vs base={n_base}/{n_done} "
            f"({100*n_base/n_done:.1f}%) vs v4.1={n_v41}/{n_done} | Qwen={cum_q:,} vs Base={cum_b:,} ({cum_pct:+.1f}% saved) "
            f"| LFM3={cum_l:,} | Carbon={cum_fc}({cum_f:,}t)",
            flush=True,
        )

    rows = [completed[t] for t in FULL_50_TASKS if t in completed]
    n = len(rows)
    pn = sum(1 for r in rows if r["passed"])
    bn = sum(1 for r in rows if r["baseline_passed"])
    vn = sum(1 for r in rows if r["v41_passed"])
    qs = sum(r["qwen_total_tokens"] for r in rows)
    bs = sum(r["baseline_total_tokens"] for r in rows)
    ls = sum(r["lfm3_total_tokens"] for r in rows)
    fs = sum(r["frontier_total_tokens"] for r in rows)
    fc = sum(r["frontier_consults"] for r in rows)
    sp = (bs - qs) / bs * 100.0 if bs else 0.0
    print("\n" + "=" * 82)
    print(" FINAL 50-PROJECT SUMMARY (`fh2 v4.4` LoRA LFM3 + Dual Gen/Fix + Selective Carbon)")
    print("=" * 82)
    print(f" Pass Rate      : v4.4={pn}/{n} ({100*pn/max(n,1):.1f}%) | Base={bn}/{n} ({100*bn/max(n,1):.1f}%) | v4.1={vn}/{n} ({100*vn/max(n,1):.1f}%)")
    print(f" Qwen4 Tokens   : {qs:,} vs Base {bs:,} (Saved: {bs-qs:+,} tok / {sp:+.1f}%)")
    print(f" Local LFM3     : {ls:,} tok ($0.00) | Frontier Carbon: {fc} consults ({fs:,} tok)")
    print(f" Active Harness : v{store.current_version()}")
    print("=" * 82)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

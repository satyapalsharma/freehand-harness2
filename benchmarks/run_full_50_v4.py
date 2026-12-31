#!/usr/bin/env python3
"""Full 50-Project Official Terminal-Bench Runner (`fh2 v4.1`):
Elephant-Goldfish Protocol + Local LFM3-1.7B System-1 (Jev + Clairic) + Colab Qwen4-35B-A3B (`Harness² v10+`)
with EXACT per-task & cumulative token accounting vs baseline (`tbench_runs` + `tbench_v2_runs`).

Zero Benchmark Leakage:
  - Never reads `solution.*` or `tests/` into any prompt, plan, or Goldfish audit.
  - Grades post-hoc via `grade_dir_blind` (`python3 -P -m pytest` with `/app` & `/tests` mapped).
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

from benchmarks.run_tbench_25 import TBENCH_25_TASKS, stage_clean_workspace
from benchmarks.run_tbench_v2_25 import TBENCH_ROUND2_25_TASKS
from benchmarks.run_tbench_v3_25 import build_review_packet, grade_dir_blind
from fh2.critic import audit_workspace_blind, critic_cast_v2_votes, extract_deliverable_candidates
from fh2.quorum import QuorumStore
from fh2.qwen_worker import CodingChunk, OpenAICompatibleQwenBackend, QwenCodingWorker
from fh2.system_one import SystemOneEngine
from fh2.tunnel import TunnelConfig

TB_ROOT = PROJECT_ROOT / "vendor" / "terminal-bench" / "original-tasks"
FULL_50_TASKS: list[str] = list(TBENCH_25_TASKS) + list(TBENCH_ROUND2_25_TASKS)


def load_all_plans() -> dict[str, str]:
    plans: dict[str, str] = {}
    for fname in ("carbon_plans_round1_full.json", "carbon_plans_round2.json"):
        p = PROJECT_ROOT / "benchmarks" / fname
        if p.is_file():
            plans.update(json.loads(p.read_text(encoding="utf-8")))
    return plans


def load_colab_baseline() -> dict[str, dict[str, Any]]:
    """Load exact baseline pass/token metrics from Colab Round 1 + Round 2 (`21/50`, `3.59M` tok)."""
    base: dict[str, dict[str, Any]] = {}
    for rel in ("tbench_runs/results.jsonl", "tbench_v2_runs/results.jsonl"):
        p = PROJECT_ROOT / "benchmarks" / rel
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            tid = r["task_id"]
            pt = int(r.get("prompt_tokens") or 0)
            ct = int(r.get("completion_tokens") or 0)
            base[tid] = {
                "passed": bool(r.get("passed")),
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "wall_s": float(r.get("wall_s") or 0.0),
            }
    return base


def _summarize_deliverables_for_goldfish(app_dir: Path, expected_paths: list[Path], modified: list[str]) -> str:
    """Build fresh-eyes disk snapshot for the stateless Goldfish auditor (ZERO builder chat!)."""
    blocks: list[str] = []
    seen: set[Path] = set()
    for p in expected_paths:
        seen.add(p.resolve())
        if p.exists() and p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace")[:900]
            blocks.append(f"### EXPECTED `{p.name}` ({p.stat().st_size} bytes)\n{txt}")
        else:
            blocks.append(f"### MISSING EXPECTED DELIVERABLE: `{p}`")
    for rel in modified[:6]:
        p = (app_dir / rel).resolve()
        if p in seen or not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")[:600]
        blocks.append(f"### CREATED/MODIFIED `{rel}` ({p.stat().st_size} bytes)\n{txt}")
    return "\n\n".join(blocks) or "(no deliverables found on disk)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", default=".fh2")
    ap.add_argument("--runs-dir", default="benchmarks/full_50_v4_colab")
    ap.add_argument("--system1-url", default="http://127.0.0.1:18081/v1")
    ap.add_argument("--system1-model", default="lfm3-1.7b")
    ap.add_argument("--goldfish-critic", action="store_true", default=True)
    ap.add_argument("--no-goldfish-critic", dest="goldfish_critic", action="store_false")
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
    store = QuorumStore(state_dir)
    tcfg = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg, timeout=180.0)
    sys1 = SystemOneEngine.from_url(
        args.system1_url or None,
        model=args.system1_model,
        confidence_threshold=0.72,
        null_threshold=0.35,
    )

    selected = FULL_50_TASKS[args.start : args.end]
    print(
        f"=== FULL 50-PROJECT OFFICIAL TERMINAL-BENCH (`fh2 v4.1` Elephant-Goldfish + LFM3 System-1) ===\n"
        f"    Range: [{args.start+1}..{args.start+len(selected)}] | Active Harness: v{store.current_version()} "
        f"| Worker: {tcfg.api_base} | System-1: {args.system1_url or 'heuristic'} "
        f"| Goldfish Critic: {args.goldfish_critic}",
        flush=True,
    )

    for offset, task_name in enumerate(selected, start=args.start + 1):
        if task_name in completed and not args.force:
            prev = completed[task_name]
            print(
                f"[{offset:2d}/50] SKIP (cached {'PASS' if prev['passed'] else 'FAIL'}) {task_name}",
                flush=True,
            )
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

        # Snapshot LFM3 System-1 usage at task start
        s1_before = sys1.snapshot_usage()
        t0 = time.perf_counter()

        # 1. System-1 [routing] (tier + pruned tool schema)
        routing = sys1.decide_routing(
            raw_instr,
            difficulty=difficulty,
            category=category,
            initial_files=initial_listing,
        )
        expected_paths = extract_deliverable_candidates(
            mapped_instr, app_dir, initial_files=initial_files_set
        )

        harness_start = f"v{store.current_version()}"
        worker = QwenCodingWorker(backend, store.active_harness_dir)

        # 2. Elephant Spec Artifact (pre-generated zero-leakage Carbon blueprint — 0 extra worker tokens!)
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
            f"## fh2 v4 Execution Contract\n"
            f"1. Turn 1: inspect existing files concisely. Turn 2-3: write complete working solution in `{app_dir}`.\n"
            f"2. Compile any scratch/test binaries in `/tmp/` only (keep `{app_dir}` clean).\n"
            f"3. Run an independent `run_cmd` verification check testing exact output paths, schemas, and edge cases before finishing."
        )

        # 3. Builder Execution (pruned tool schema + tighter KV compaction + live LFM3 [bounds] guard)
        c1 = CodingChunk(
            chunk_id=f"f50v4-{task_name}-builder",
            title=f"fh2 v4 Builder: {task_name} ({difficulty}/{routing.tier})",
            instruction=orch_instruction,
            workdir=str(app_dir),
            max_turns=routing.max_turns,
            reasoning_effort=routing.reasoning_effort,
            expected_files=[str(p) for p in expected_paths],
            require_verify_run=True,
            max_tokens=routing.max_tokens,
            max_wall_s=360.0,
            reasoning_schedule=routing.reasoning_schedule,
            context_compact_tokens=7500,  # Tighter KV sliding compaction to save prompt tokens
            allowed_tools=routing.allowed_tools,
            read_only=False,
            system_one=sys1,
        )
        store.archive_chunk(c1, app_dir)
        r1 = worker.execute_chunk(c1)

        # Tunnel-down circuit breaker via System-1 [recovery]
        if r1.tool_calls == 0 and r1.error:
            rdec = sys1.decide_recovery(r1.error)
            if rdec.choice == "tunnel_down" or any(
                tok in r1.error for tok in ("HTTP Error 530", "HTTP Error 502", "URLError", "nodename")
            ):
                print(
                    f"\n[ABORT] Tunnel unreachable at [{offset:2d}/50] {task_name}: {r1.error}\n"
                    f"        {len(completed)} prior tasks safely cached in {results_file}.",
                    flush=True,
                )
                return 2

        q_ptok = r1.prompt_tokens
        q_ctok = r1.completion_tokens
        q_think = r1.think_chars
        total_turns = r1.turns
        total_tools = r1.tool_calls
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

        # 4. STATELESS GOLDFISH AUDITOR (Google Elephant-Goldfish Model)
        #    Receives ZERO builder chat history — sees ONLY task spec + actual files on disk!
        goldfish_findings: list[str] = list(audit.findings)
        goldfish_verdict = "skip"
        goldfish_tokens = 0
        deliv_snapshot = _summarize_deliverables_for_goldfish(app_dir, expected_paths, all_modified)

        # Run 1-turn stateless Goldfish critic on medium/hard tasks when deterministic audit passed
        # (catches semantic/format/edge-case mismatches invisible to file-existence checks!)
        if args.goldfish_critic and not audit.needs_followup and difficulty in ("medium", "hard") and not hit_max:
            gf_worker = QwenCodingWorker(backend, store.active_harness_dir)
            gf_chunk = CodingChunk(
                chunk_id=f"f50v4-{task_name}-goldfish",
                title=f"Stateless Goldfish Audit: {task_name}",
                instruction=(
                    "You are a STATELESS GOLDFISH CODE AUDITOR. You have ZERO history of how this solution was built.\n"
                    "Compare the Task Spec strictly against the actual workspace files below (or inspect briefly with `read_file`/`run_cmd`).\n"
                    "Check ONLY concrete, verifiable bugs: wrong file path/name, wrong output format/headers/rounding/sort order, "
                    "broken edge cases, or unimplemented spec requirements.\n"
                    "Reply concisely ending with EITHER:\n"
                    "  GOLDFISH_VERDICT: PASS\n"
                    "OR:\n"
                    "  GOLDFISH_VERDICT: REVISE\n"
                    "  - <exact concrete defect>\n\n"
                    f"## Task Spec\n{mapped_instr[:2600]}\n\n"
                    f"## Actual Workspace Files on Disk\n{deliv_snapshot[:3000]}"
                ),
                workdir=str(app_dir),
                max_turns=2,
                reasoning_effort="off",
                max_tokens=1024,
                max_wall_s=60.0,
                allowed_tools=["read_file", "run_cmd"],
                read_only=True,
            )
            gf_res = gf_worker.execute_chunk(gf_chunk)
            q_ptok += gf_res.prompt_tokens
            q_ctok += gf_res.completion_tokens
            q_think += gf_res.think_chars
            goldfish_tokens = gf_res.prompt_tokens + gf_res.completion_tokens
            total_turns += gf_res.turns
            total_tools += gf_res.tool_calls
            if "GOLDFISH_VERDICT: REVISE" in (gf_res.summary or "").upper():
                goldfish_verdict = "revise"
                goldfish_findings.append(f"Goldfish stateless audit defects:\n{gf_res.summary[:900]}")
            else:
                goldfish_verdict = "pass"

        # 5. Local LFM3-1.7B System-1 [verification]
        vdec = sys1.decide_verification(
            instruction=mapped_instr[:1800],
            deliverable_summary=deliv_snapshot[:1800],
            verify_output=r1.verify_output,
            audit_findings=goldfish_findings,
            revision_count=0,
            max_revisions=1,
        )

        # Harness² Quorum votes (multi-component, >3 votes evolves Harness² live!)
        votes = critic_cast_v2_votes(
            store,
            task_name=f"f50v4-{task_name}",
            trajectory=r1.trajectory,
            audit=audit,
            hit_max_turns=hit_max,
            worker_backend=None,
        )
        evolved_to = [v["new_version"] for v in votes if v.get("merged") and v.get("new_version")]

        # 6. Bounded Revision Chunk (only if deterministic audit, Goldfish, or LFM3 [verification] flagged defects)
        used_revision = False
        needs_rev = bool(goldfish_findings) or (vdec.choice == "revise" and not vdec.deferred) or r1.escalate_requested
        if needs_rev:
            used_revision = True
            worker2 = QwenCodingWorker(backend, store.active_harness_dir)
            findings_bullets = "\n".join(f"- {f}" for f in goldfish_findings) or (
                f"- System-1 reviewer flagged potential issue ({vdec.rationale}). Verify spec edge cases."
            )
            c2 = CodingChunk(
                chunk_id=f"f50v4-{task_name}-revise",
                title=f"Goldfish Revision: {task_name}",
                instruction=(
                    f"## Stateless Goldfish Revision for `{task_name}`\n"
                    f"Fix ONLY the concrete defects listed below in `{app_dir}`:\n"
                    f"{findings_bullets}\n\n"
                    f"Task Spec reminder:\n{mapped_instr[:1800]}\n\n"
                    f"After fixing, run a clean `run_cmd` check confirming every expected file exists, "
                    f"matches the exact required format, and no scratch/test files remain."
                ),
                workdir=str(app_dir),
                max_turns=6,
                reasoning_effort="off",
                expected_files=[str(p) for p in expected_paths],
                require_verify_run=True,
                max_tokens=3072,
                max_wall_s=180.0,
                context_compact_tokens=7500,
                allowed_tools=["read_file", "edit_file", "write_file", "run_cmd", "update_todos"],
                read_only=False,
                system_one=sys1,
            )
            r2 = worker2.execute_chunk(c2)
            q_ptok += r2.prompt_tokens
            q_ctok += r2.completion_tokens
            q_think += r2.think_chars
            total_turns += r2.turns
            total_tools += r2.tool_calls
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

        # Save zero-leakage review packet for future SFT fine-tuning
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

        # 7. Blind post-hoc official pytest grading
        passed, tail = grade_dir_blind(tdir, task_run_dir, app_dir, "f50v4")

        binfo = baseline.get(task_name) or {}
        base_tot = int(binfo.get("total_tokens") or 0)
        base_pass = binfo.get("passed")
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
            "routing_lfm3_deferred": routing.decision.deferred,
            "goldfish_verdict": goldfish_verdict,
            "goldfish_tokens": goldfish_tokens,
            "verify_lfm3_choice": vdec.choice,
            "verify_lfm3_conf": vdec.confidence,
            "bounds_escalated": r1.escalate_requested,
            "passed": passed,
            "baseline_passed": base_pass,
            "turns": total_turns,
            "tool_calls": total_tools,
            "used_revision": used_revision,
            "wall_s": wall_s,
            "qwen_prompt_tokens": q_ptok,
            "qwen_completion_tokens": q_ctok,
            "qwen_total_tokens": q_tot,
            "qwen_think_chars": q_think,
            "lfm3_calls": s1_calls,
            "lfm3_prompt_tokens": s1_ptok,
            "lfm3_completion_tokens": s1_ctok,
            "lfm3_total_tokens": s1_tot,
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

        # Live cumulative scoreboard
        all_rows = list(completed.values())
        n_done = len(all_rows)
        n_pass = sum(1 for r in all_rows if r["passed"])
        n_base_pass = sum(1 for r in all_rows if r.get("baseline_passed"))
        cum_qwen = sum(int(r.get("qwen_total_tokens") or 0) for r in all_rows)
        cum_lfm3 = sum(int(r.get("lfm3_total_tokens") or 0) for r in all_rows)
        cum_base = sum(int(r.get("baseline_total_tokens") or 0) for r in all_rows)
        cum_saved_pct = round(((cum_base - cum_qwen) / cum_base) * 100.0, 1) if cum_base > 0 else 0.0

        status = "PASS" if passed else "FAIL"
        b_tag = "PASS" if base_pass else "FAIL"
        ev_str = f" EVOLVED->{evolved_to}" if evolved_to else ""
        print(
            f"[{offset:2d}/50] {status:4s} (base={b_tag}) | {task_name:32s} | {difficulty:6s}/{routing.tier:14s} "
            f"| Qwen={q_tot:6,} tok ({tok_saved_pct:+5.1f}%) | LFM3={s1_tot:5,} tok | GF={goldfish_verdict:6s} "
            f"| {wall_s:5.1f}s{ev_str}\n"
            f"        CUM [{n_done:2d}/50]: v4={n_pass}/{n_done} ({100*n_pass/n_done:.1f}%) vs base={n_base_pass}/{n_done} "
            f"({100*n_base_pass/n_done:.1f}%) | Qwen={cum_qwen:,} vs Base={cum_base:,} ({cum_saved_pct:+.1f}% saved) | LFM3={cum_lfm3:,} tok",
            flush=True,
        )

    # Final Summary
    rows = [completed[t] for t in FULL_50_TASKS if t in completed]
    n = len(rows)
    passed_n = sum(1 for r in rows if r["passed"])
    base_n = sum(1 for r in rows if r.get("baseline_passed"))
    q_sum = sum(r["qwen_total_tokens"] for r in rows)
    l_sum = sum(r["lfm3_total_tokens"] for r in rows)
    b_sum = sum(r["baseline_total_tokens"] for r in rows)
    saved_n = b_sum - q_sum
    saved_pct = (saved_n / b_sum * 100.0) if b_sum else 0.0
    print("\n" + "=" * 78)
    print(f" FINAL 50-PROJECT SUMMARY (`fh2 v4.1` Elephant-Goldfish + LFM3 System-1)")
    print("=" * 78)
    print(f" Pass Rate      : {passed_n}/{n} ({100*passed_n/max(n,1):.1f}%)  vs Baseline: {base_n}/{n} ({100*base_n/max(n,1):.1f}%)")
    print(f" Qwen4 Tokens   : {q_sum:,}  vs Baseline: {b_sum:,}  (Saved: {saved_n:+,} tok / {saved_pct:+.1f}%)")
    print(f" LFM3 Tokens    : {l_sum:,}  (local 1.7B, $0.00 cost)")
    print(f" Active Harness : v{store.current_version()}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

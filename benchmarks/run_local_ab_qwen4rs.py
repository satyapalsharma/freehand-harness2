#!/usr/bin/env python3
"""Paired A/B Benchmark Runner on Local `qwen4-rs` Endpoint (Zero Benchmark Leakage).

Runs an apples-to-apples comparison on the EXACT same local `qwen4-rs` model/quant:
  - `--arm base`   : Raw Baseline (`v0` seed harness, raw `task.yaml`, no blueprints, no `v3` router/gates).
  - `--arm v3`     : Full `fh2 v3` (`Harness² v7+`, Carbon blueprints, Plan-First-Then-Off, Stop gates,
                     context compaction, live Quorum evolution) + saves `app_stage1_snapshot/` & `review_packet.json`.
  - `--arm review` : Interactive Frontier Review Chunk 2 on flagged Arm-B tasks (authored before grading!).
  - `--arm grade`  : Blind external `pytest` (`python3 -P`, `/app` & `/tests` mapped) across Base vs v3 S1 vs v3+Review!
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["GIT_TERMINAL_PROMPT"] = "0"

from benchmarks.run_tbench_25 import TBENCH_25_TASKS, stage_clean_workspace
from benchmarks.run_tbench_v3_25 import build_review_packet, grade_dir_blind
from fh2.critic import audit_workspace_blind, critic_cast_v2_votes, extract_deliverable_candidates
from fh2.quorum import QuorumStore
from fh2.qwen_worker import CodingChunk, OpenAICompatibleQwenBackend, QwenCodingWorker
from fh2.router import route_task
from fh2.tunnel import TunnelConfig

TB_ROOT = PROJECT_ROOT / "vendor" / "terminal-bench" / "original-tasks"


def run_arm_base(args: argparse.Namespace) -> int:
    state_dir = (PROJECT_ROOT / args.state_dir).resolve()
    runs_dir = (PROJECT_ROOT / args.runs_dir / "arm_base").resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_file = runs_dir / "base_runs.jsonl"

    done_ids: set[str] = set()
    if log_file.is_file() and not args.force:
        for ln in log_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["task_id"])

    v0_harness = state_dir / "harness_versions" / "v0"
    tcfg = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg, timeout=180.0)

    selected = TBENCH_25_TASKS[args.start : args.end]
    print(
        f"=== ARM A (BASE: Seed Harness v0, Raw Prompt, No v3) on `qwen4-rs` "
        f"[{args.start+1}..{args.start+len(selected)}] | prompt_tools_mode={backend.prompt_tools_mode} ===",
        flush=True,
    )

    for offset, task_name in enumerate(selected, start=args.start + 1):
        if task_name in done_ids and not args.force:
            print(f"[BASE {offset:2d}/{args.end}] SKIP (cached) {task_name}", flush=True)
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

        worker = QwenCodingWorker(backend, v0_harness)
        t0 = time.perf_counter()
        c = CodingChunk(
            chunk_id=f"local-base-{task_name}",
            title=f"Base: {task_name}",
            instruction=f"Working directory: `{app_dir}`.\n\n{mapped_instr}",
            workdir=str(app_dir),
            max_turns=8,
            reasoning_effort="off",
            require_verify_run=False,
            max_tokens=2048,
            max_wall_s=300.0,
            context_compact_tokens=9500,
        )
        res = worker.execute_chunk(c)
        wall_s = round(time.perf_counter() - t0, 2)
        passed, pout = grade_dir_blind(tdir, task_run_dir, app_dir, "base")

        rec = {
            "index": offset,
            "task_id": task_name,
            "difficulty": difficulty,
            "category": category,
            "passed": passed,
            "turns": res.turns,
            "tool_calls": res.tool_calls,
            "wall_s": wall_s,
            "error": res.error,
            "pytest_tail": pout[-500:],
        }
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        badge = "PASS" if passed else "FAIL"
        print(
            f"[BASE {offset:2d}/{args.end}] {badge:4s} | {task_name:30s} | {difficulty:6s} | "
            f"turns={res.turns:2d} | tc={res.tool_calls:2d} | {wall_s:5.1f}s",
            flush=True,
        )

    rows = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_pass = sum(1 for r in rows if r["passed"])
    print(f"\n=== ARM A (BASE v0) COMPLETE: {n_pass}/{len(rows)} ({100.0*n_pass/max(1,len(rows)):.1f}%) ===", flush=True)
    return 0


def run_arm_v3(args: argparse.Namespace) -> int:
    state_dir = (PROJECT_ROOT / args.state_dir).resolve()
    runs_dir = (PROJECT_ROOT / args.runs_dir / "arm_v3").resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_file = runs_dir / "v3_stage1.jsonl"

    done_ids: set[str] = set()
    if log_file.is_file() and not args.force:
        for ln in log_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["task_id"])

    plans_path = PROJECT_ROOT / "benchmarks" / "carbon_plans_round1_full.json"
    carbon_plans: dict[str, str] = json.loads(plans_path.read_text(encoding="utf-8"))

    store = QuorumStore(state_dir)
    tcfg = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg, timeout=180.0)

    selected = TBENCH_25_TASKS[args.start : args.end]
    print(
        f"=== ARM B (`fh2 v3` + Evolved Harness v{store.current_version()} + Carbon Blueprints) on `qwen4-rs` "
        f"[{args.start+1}..{args.start+len(selected)}] ===",
        flush=True,
    )

    for offset, task_name in enumerate(selected, start=args.start + 1):
        if task_name in done_ids and not args.force:
            print(f"[V3   {offset:2d}/{args.end}] SKIP (cached) {task_name}", flush=True)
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
        profile = route_task(raw_instr, difficulty=difficulty, category=category)
        expected_paths = extract_deliverable_candidates(mapped_instr, app_dir, initial_files=initial_files_set)

        harness_start = f"v{store.current_version()}"
        worker = QwenCodingWorker(backend, store.active_harness_dir)
        t0 = time.perf_counter()

        plan_section = ""
        if task_name in carbon_plans:
            plan_section = (
                f"\n\n## Frontier Orchestrator (Carbon) Execution Plan\n"
                f"{carbon_plans[task_name].replace('/app', str(app_dir))}"
            )

        orch_instruction = (
            f"Working directory (`{app_dir}`): files = {initial_listing or ['(empty)']}.\n\n"
            f"## Task Specification\n{mapped_instr}"
            f"{plan_section}\n\n"
            f"## Execution Rules\n"
            f"1. Turn 1: inspect existing files. Turn 2-3: write complete working solution.\n"
            f"2. Run one `run_cmd` verification check inspecting exact outputs & edge cases, then stop cleanly."
        )

        # Compact schedule tailored for `qwen4-rs` NVMe latency while keeping Plan-First-Then-Off
        local_sched = {1: ("low", 1536), 2: ("off", 2560)} if profile.tier != "fast_exec" else {1: ("off", 2048)}

        c1 = CodingChunk(
            chunk_id=f"local-v3-{task_name}-c1",
            title=f"v3: {task_name} ({difficulty})",
            instruction=orch_instruction,
            workdir=str(app_dir),
            max_turns=9,
            reasoning_effort="low" if profile.tier != "fast_exec" else "off",
            expected_files=[str(p) for p in expected_paths],
            require_verify_run=True,
            max_tokens=2560,
            max_wall_s=300.0,
            reasoning_schedule=local_sched,
            context_compact_tokens=9500,
        )
        store.archive_chunk(c1, app_dir)
        r1 = worker.execute_chunk(c1)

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
        votes = critic_cast_v2_votes(
            store,
            task_name=f"lrs-{task_name}",
            trajectory=r1.trajectory,
            audit=audit,
            hit_max_turns=hit_max,
            worker_backend=None,
        )
        evolved_to = [v["new_version"] for v in votes if v.get("merged") and v.get("new_version")]

        total_turns = r1.turns
        total_tools = r1.tool_calls
        last_traj = r1.trajectory
        last_summary = r1.summary
        used_auto_c2 = False

        if audit.needs_followup:
            used_auto_c2 = True
            worker2 = QwenCodingWorker(backend, store.active_harness_dir)
            findings_bullets = "\n".join(f"- {f}" for f in audit.findings)
            c2 = CodingChunk(
                chunk_id=f"local-v3-{task_name}-c2",
                title=f"Fix & verify: {task_name}",
                instruction=(
                    f"Continue in `{app_dir}`.\nAudit findings:\n{findings_bullets}\n\n"
                    f"Task:\n{mapped_instr}\n\nFix immediately, run `run_cmd` verify, and clean temp files."
                ),
                workdir=str(app_dir),
                max_turns=5,
                reasoning_effort="off",
                expected_files=[str(p) for p in expected_paths],
                require_verify_run=True,
                max_tokens=2048,
                max_wall_s=180.0,
                context_compact_tokens=9500,
            )
            r2 = worker2.execute_chunk(c2)
            total_turns += r2.turns
            total_tools += r2.tool_calls
            last_traj = r2.trajectory
            last_summary = r2.summary

        wall_s = round(time.perf_counter() - t0, 2)

        snap_dir = task_run_dir / "app_stage1_snapshot"
        if snap_dir.exists():
            shutil.rmtree(snap_dir)
        shutil.copytree(app_dir, snap_dir, symlinks=True)

        post_audit = audit_workspace_blind(
            app_dir=app_dir,
            expected_deliverables=expected_paths,
            initial_files=initial_files_set,
            trajectory=last_traj,
            turns=total_turns,
            difficulty=difficulty,
            hit_max_turns=False,
        )
        packet = build_review_packet(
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
        (task_run_dir / "review_packet.json").write_text(
            json.dumps(packet, indent=2) + "\n", encoding="utf-8"
        )

        rec = {
            "index": offset,
            "task_id": task_name,
            "difficulty": difficulty,
            "category": category,
            "harness_start": harness_start,
            "harness_end": f"v{store.current_version()}",
            "evolved_versions": evolved_to,
            "used_auto_c2": used_auto_c2,
            "post_audit_findings": post_audit.findings,
            "turns": total_turns,
            "tool_calls": total_tools,
            "wall_s": wall_s,
        }
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        evo_str = f" [HARNESS UPGRADED -> v{evolved_to[-1]}!]" if evolved_to else ""
        print(
            f"[V3   {offset:2d}/{args.end}] S1 DONE | {task_name:30s} | {difficulty:6s} | "
            f"turns={total_turns:2d} | tc={total_tools:2d} | {wall_s:5.1f}s | h={harness_start}{evo_str}",
            flush=True,
        )
    return 0


def run_arm_review(args: argparse.Namespace) -> int:
    state_dir = (PROJECT_ROOT / args.state_dir).resolve()
    runs_dir = (PROJECT_ROOT / args.runs_dir / "arm_v3").resolve()
    reviews_path = (PROJECT_ROOT / args.reviews_file).resolve()
    reviews: dict[str, str] = json.loads(reviews_path.read_text(encoding="utf-8"))

    store = QuorumStore(state_dir)
    tcfg = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg, timeout=180.0)
    review_log = runs_dir / "v3_stage2_review.jsonl"

    print(f"=== ARM B STAGE 2: Interactive Frontier Review on {len(reviews)} tasks (Harness v{store.current_version()}) ===", flush=True)
    for idx, (task_name, note) in enumerate(reviews.items(), 1):
        tdir = TB_ROOT / task_name
        meta = yaml.safe_load((tdir / "task.yaml").read_text(encoding="utf-8"))
        raw_instr = str(meta.get("instruction") or "").strip()
        app_dir = runs_dir / task_name / "app"
        worker = QwenCodingWorker(backend, store.active_harness_dir)
        t0 = time.perf_counter()
        res = worker.execute_chunk(
            CodingChunk(
                chunk_id=f"local-v3-{task_name}-review",
                title=f"Frontier Review Fix: {task_name}",
                instruction=(
                    f"Working directory: `{app_dir}`.\n\n"
                    f"## Frontier Code & Output Review\n{note.replace('/app', str(app_dir))}\n\n"
                    f"## Original Task\n{raw_instr.replace('/app', str(app_dir))}\n\n"
                    "Apply the exact fixes requested, verify with `run_cmd`, and clean any temporary files."
                ),
                workdir=str(app_dir),
                max_turns=6,
                reasoning_effort="off",
                require_verify_run=True,
                max_tokens=2560,
                max_wall_s=240.0,
                context_compact_tokens=9500,
            )
        )
        wall_s = round(time.perf_counter() - t0, 2)
        with review_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"task_id": task_name, "turns": res.turns, "wall_s": wall_s, "summary": res.summary[:300]}) + "\n")
        print(f"[REV  {idx:2d}/{len(reviews):2d}] DONE | {task_name:30s} | turns={res.turns:2d} | {wall_s:5.1f}s", flush=True)
    return 0


def run_arm_grade(args: argparse.Namespace) -> int:
    root_runs = (PROJECT_ROOT / args.runs_dir).resolve()
    base_dir = root_runs / "arm_base"
    v3_dir = root_runs / "arm_v3"

    base_map = {
        r["task_id"]: r
        for r in (
            json.loads(l) for l in (base_dir / "base_runs.jsonl").read_text().splitlines() if l.strip()
        )
    } if (base_dir / "base_runs.jsonl").is_file() else {}
    v3_map = {
        r["task_id"]: r
        for r in (
            json.loads(l) for l in (v3_dir / "v3_stage1.jsonl").read_text().splitlines() if l.strip()
        )
    } if (v3_dir / "v3_stage1.jsonl").is_file() else {}
    rev_ids = {
        json.loads(l)["task_id"]
        for l in (v3_dir / "v3_stage2_review.jsonl").read_text().splitlines()
        if l.strip()
    } if (v3_dir / "v3_stage2_review.jsonl").is_file() else set()

    selected = TBENCH_25_TASKS[args.start : args.end]
    base_ok = s1_ok = s2_ok = 0
    out_rows = []
    for offset, task_name in enumerate(selected, start=args.start + 1):
        tdir = TB_ROOT / task_name
        b_pass = bool(base_map.get(task_name, {}).get("passed", False))
        p1, out1 = grade_dir_blind(tdir, v3_dir / task_name, v3_dir / task_name / "app_stage1_snapshot", "s1")
        if task_name in rev_ids:
            p2, out2 = grade_dir_blind(tdir, v3_dir / task_name, v3_dir / task_name / "app", "s2")
        else:
            p2, out2 = p1, out1
        base_ok += int(b_pass)
        s1_ok += int(p1)
        s2_ok += int(p2)
        rec = {
            "index": offset,
            "task_id": task_name,
            "difficulty": v3_map.get(task_name, {}).get("difficulty", ""),
            "base_passed": b_pass,
            "v3_s1_passed": p1,
            "v3_final_passed": p2,
            "frontier_reviewed": task_name in rev_ids,
            "base_wall_s": base_map.get(task_name, {}).get("wall_s", 0.0),
            "v3_wall_s": v3_map.get(task_name, {}).get("wall_s", 0.0),
            "v3_s1_pytest_tail": out1[-400:],
            "v3_final_pytest_tail": out2[-500:],
        }
        out_rows.append(rec)
        print(
            f"[{offset:2d}/{args.end}] BASE={'PASS' if b_pass else 'FAIL':4s} | "
            f"V3_S1={'PASS' if p1 else 'FAIL':4s} | V3+REV={'PASS' if p2 else 'FAIL':4s} | {task_name}",
            flush=True,
        )

    (root_runs / "ab_comparison.jsonl").write_text("\n".join(json.dumps(r) for r in out_rows) + "\n")
    n = len(selected)
    print(
        f"\n=== LOCAL `qwen4-rs` PAIRED A/B SUMMARY ({n} Tasks) ===\n"
        f"  Arm A — Base (`v0` seed, raw prompt)         : {base_ok}/{n} ({100*base_ok/n:.1f}%)\n"
        f"  Arm B — `fh2 v3` Stage 1 (`v7+` autonomous)  : {s1_ok}/{n} ({100*s1_ok/n:.1f}%)\n"
        f"  Arm B — `fh2 v3` + Frontier Review (Full)    : {s2_ok}/{n} ({100*s2_ok/n:.1f}%)",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=("base", "v3", "review", "grade"))
    ap.add_argument("--state-dir", default=".fh2")
    ap.add_argument("--runs-dir", default="benchmarks/local_ab_qwen4rs")
    ap.add_argument("--reviews-file", default="benchmarks/frontier_chunk2_reviews_local_ab.json")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=12)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.arm == "base":
        return run_arm_base(args)
    if args.arm == "v3":
        return run_arm_v3(args)
    if args.arm == "review":
        return run_arm_review(args)
    return run_arm_grade(args)


if __name__ == "__main__":
    raise SystemExit(main())

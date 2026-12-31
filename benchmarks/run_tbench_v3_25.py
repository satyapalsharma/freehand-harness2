#!/usr/bin/env python3
"""Zero-Leakage 3-Stage `fh2 v3` Dual-Harness Benchmark Runner (25 Official Terminal-Bench Tasks).

Stages (100% Zero Benchmark Leakage — external `pytest` NEVER runs until Stage 3!):
  - `--stage worker` (Stage 1):
      Runs `Qwen4-35B-A3B` on all 25 Round-1 tasks using `fh2 v3` (`0.3.0`):
        * `Plan-First-Then-Off` turn-level reasoning schedule (`fh2.router.route_task`)
        * `min_p=0.05` + `repeat_penalty=1.05` + Thinking-Exhaustion Auto-Downgrade
        * Thresholded `>9,500`-token sliding-window context compaction
        * Live `Harness²` Quorum evolution (`v7 -> v8+`, including `c8` `Stop` hook wiring!)
      Saves `app_stage1_snapshot/` + zero-leakage `review_packet.json` per task (NO `pytest` yet!).
  - `--stage review` (Stage 2):
      Applies surgical Frontier Orchestrator Chunk 2 instructions (`benchmarks/frontier_chunk2_reviews_v3.json`)
      authored strictly from `review_packet.json` BEFORE grading, dispatching targeted Chunk 2 fixes to `Qwen4`.
  - `--stage grade` (Stage 3):
      Post-hoc blind external `pytest` (`python3 -P`, `/app` & `/tests` mapped) grading BOTH:
        1. `app_stage1_snapshot/` -> Pure `fh2 v3` Worker score (measures Opt #2/#3/#4 + `v7->v8+`)
        2. `app/`                 -> Full Dual-Harness score (measures Opt #1 Interactive Frontier Review!)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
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
from fh2.critic import audit_workspace_blind, critic_cast_v2_votes, extract_deliverable_candidates
from fh2.quorum import QuorumStore
from fh2.qwen_worker import CodingChunk, OpenAICompatibleQwenBackend, QwenCodingWorker
from fh2.router import route_task
from fh2.tunnel import TunnelConfig

TB_ROOT = PROJECT_ROOT / "vendor" / "terminal-bench" / "original-tasks"


def grade_dir_blind(tdir: Path, eval_parent: Path, app_dir: Path, label: str) -> tuple[bool, str]:
    """Post-hoc blind external pytest grading with `-P` safe path and `/app` + `/tests` mapping."""
    eval_dir = eval_parent / f"_external_eval_{label}"
    if eval_dir.exists():
        shutil.rmtree(eval_dir)
    shutil.copytree(tdir / "tests", eval_dir)

    for pyf in eval_dir.rglob("*.py"):
        txt = pyf.read_text(encoding="utf-8", errors="replace")
        pyf.write_text(
            txt.replace("/app", str(app_dir)).replace("/tests", str(eval_dir)),
            encoding="utf-8",
        )
    try:
        proc = subprocess.run(
            [sys.executable, "-P", "-m", "pytest", "-q", "-W", "ignore", str(eval_dir / "test_outputs.py")],
            cwd=str(app_dir),
            env={**os.environ, "TEST_DIR": str(eval_dir)},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode == 0, out[-1500:]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT: external pytest exceeded 120s"


def build_review_packet(
    *,
    task_name: str,
    difficulty: str,
    category: str,
    raw_instr: str,
    app_dir: Path,
    initial_files: set[str],
    expected_paths: list[Path],
    audit_dict: dict[str, Any],
    trajectory: str,
    summary: str,
    turns: int,
    wall_s: float,
) -> dict[str, Any]:
    """Build a compact zero-leakage workspace inspection packet for the Frontier Reviewer."""
    files_info: list[dict[str, Any]] = []
    previews: dict[str, str] = {}
    for p in sorted(app_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part == ".git" or part == "__pycache__" or part == ".fh2_harness" for part in p.parts):
            continue
        rel = str(p.relative_to(app_dir))
        sz = p.stat().st_size
        is_new = rel not in initial_files
        files_info.append({"path": rel, "size": sz, "new": is_new})
        if (is_new or p in expected_paths) and sz > 0 and sz <= 200_000:
            try:
                txt = p.read_text(encoding="utf-8")
                if len(txt) > 1200:
                    previews[rel] = txt[:750] + "\n...[middle omitted]...\n" + txt[-400:]
                else:
                    previews[rel] = txt
            except UnicodeDecodeError:
                previews[rel] = f"<binary {sz} bytes>"

    git_status = ""
    if (app_dir / ".git").exists():
        gp = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(app_dir), capture_output=True, text=True, timeout=10
        )
        git_status = gp.stdout.strip()
    elif (app_dir / "repo" / ".git").exists():
        gp = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(app_dir / "repo"),
            capture_output=True,
            text=True,
            timeout=10,
        )
        git_status = gp.stdout.strip()

    return {
        "task_id": task_name,
        "difficulty": difficulty,
        "category": category,
        "instruction_excerpt": raw_instr[:1500],
        "expected_paths": [str(p.relative_to(app_dir)) for p in expected_paths if app_dir in p.parents],
        "files": files_info[:40],
        "deliverable_previews": previews,
        "git_status": git_status,
        "audit": audit_dict,
        "turns": turns,
        "wall_s": wall_s,
        "worker_summary": summary[:600],
        "trajectory_tail": trajectory[-1800:],
    }


def run_stage_worker(args: argparse.Namespace) -> int:
    state_dir = (PROJECT_ROOT / args.state_dir).resolve()
    runs_dir = (PROJECT_ROOT / args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    stage1_log = runs_dir / "stage1_worker.jsonl"

    done_ids: set[str] = set()
    if stage1_log.is_file() and not args.force:
        for ln in stage1_log.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["task_id"])

    plans_path = PROJECT_ROOT / "benchmarks" / "carbon_plans_round1_full.json"
    carbon_plans: dict[str, str] = json.loads(plans_path.read_text(encoding="utf-8"))

    store = QuorumStore(state_dir)
    tcfg = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg, timeout=240.0)

    selected = TBENCH_25_TASKS[args.start : args.end]
    print(
        f"=== Stage 1 (`fh2 v3` Worker: Plan-First-Then-Off + Compaction + Sampling Fix) "
        f"[{args.start+1}..{args.start+len(selected)}] | Active Harness: v{store.current_version()} ===",
        flush=True,
    )

    for offset, task_name in enumerate(selected, start=args.start + 1):
        if task_name in done_ids and not args.force:
            print(f"[{offset:2d}/25] SKIP Stage 1 (cached) {task_name}", flush=True)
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
        initial_listing = sorted(initial_files_set)[:30]

        profile = route_task(raw_instr, difficulty=difficulty, category=category)
        expected_paths = extract_deliverable_candidates(
            mapped_instr, app_dir, initial_files=initial_files_set
        )

        harness_ver_start = f"v{store.current_version()}"
        worker = QwenCodingWorker(backend, store.active_harness_dir)
        t0 = time.perf_counter()

        plan_section = ""
        if task_name in carbon_plans:
            plan_section = (
                f"\n\n## Frontier Orchestrator (Carbon) Bite-Sized Execution Blueprint\n"
                f"{carbon_plans[task_name].replace('/app', str(app_dir))}"
            )

        orch_instruction = (
            f"Working directory (`{app_dir}`): initial files = {initial_listing or ['(empty directory)']}.\n\n"
            f"## Official Task Specification\n{mapped_instr}"
            f"{plan_section}\n\n"
            f"## fh2 v3 Execution & Self-Verification Contract\n"
            f"1. Turn 1: inspect existing workspace files first (`read_file` or `run_cmd`).\n"
            f"2. Turn 2-3: write a complete working solution inside `{app_dir}` early (never spend all turns thinking without writing code; for large outputs write a compact Python/C generator script).\n"
            f"3. Run an independent edge-case verification check via `run_cmd` inspecting exact output paths, schemas, and formatting, and remove any temporary scratch files before finishing."
        )

        c1 = CodingChunk(
            chunk_id=f"tb3-{task_name}-c1",
            title=f"TB v3: {task_name} ({difficulty}/{profile.tier})",
            instruction=orch_instruction,
            workdir=str(app_dir),
            max_turns=profile.max_turns_chunk1,
            reasoning_effort=profile.reasoning_effort,
            expected_files=[str(p) for p in expected_paths],
            require_verify_run=True,
            max_tokens=profile.max_tokens,
            max_wall_s=300.0,
            reasoning_schedule=profile.reasoning_schedule,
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
            task_name=f"v3-{task_name}",
            trajectory=r1.trajectory,
            audit=audit,
            hit_max_turns=hit_max,
            worker_backend=None,
        )
        evolved_to = [v["new_version"] for v in votes if v.get("merged") and v.get("new_version")]

        total_turns = r1.turns
        total_tools = r1.tool_calls
        total_ptoks = r1.prompt_tokens
        total_ctoks = r1.completion_tokens
        total_think = r1.think_chars
        last_traj = r1.trajectory
        last_summary = r1.summary
        used_auto_c2 = False

        # Automatic blind rescue chunk inside Stage 1 when worker audit detects missing/broken deliverables
        if audit.needs_followup or "ERROR:" in "\n".join(r1.trajectory.splitlines()[-4:]):
            used_auto_c2 = True
            worker_v_curr = QwenCodingWorker(backend, store.active_harness_dir)
            findings_bullets = "\n".join(f"- {f}" for f in audit.findings) or (
                "- Last command reported an error; fix and verify cleanly."
            )
            c2 = CodingChunk(
                chunk_id=f"tb3-{task_name}-auto-c2",
                title=f"Finalize & verify: {task_name}",
                instruction=(
                    f"Continue in `{app_dir}`.\n\n"
                    f"## Automated Workspace Audit Findings\n{findings_bullets}\n\n"
                    f"## Original Task Specification\n{mapped_instr}\n\n"
                    "Fix every issue above immediately (write/update target deliverables now), run a concrete "
                    "edge-case verification check via `run_cmd`, and clean up temporary scratch files."
                ),
                workdir=str(app_dir),
                max_turns=profile.max_turns_chunk2,
                reasoning_effort="off",
                expected_files=[str(p) for p in expected_paths],
                require_verify_run=True,
                max_tokens=4096,
                max_wall_s=180.0,
                reasoning_schedule={1: ("low", 2048), 2: ("off", 4096)},
                context_compact_tokens=9500,
            )
            r2 = worker_v_curr.execute_chunk(c2)
            total_turns += r2.turns
            total_tools += r2.tool_calls
            total_ptoks += r2.prompt_tokens
            total_ctoks += r2.completion_tokens
            total_think += r2.think_chars
            last_traj = r2.trajectory
            last_summary = r2.summary

        wall_s = round(time.perf_counter() - t0, 2)

        # Save clean Stage-1 snapshot BEFORE Stage 2 Frontier Review touches `app_dir`!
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
            "router_tier": profile.tier,
            "harness_start": harness_ver_start,
            "harness_end": f"v{store.current_version()}",
            "evolved_versions": evolved_to,
            "used_auto_c2": used_auto_c2,
            "post_audit_findings": post_audit.findings,
            "turns": total_turns,
            "tool_calls": total_tools,
            "prompt_tokens": total_ptoks,
            "completion_tokens": total_ctoks,
            "think_chars": total_think,
            "wall_s": wall_s,
            "votes_cast": len(votes),
        }
        with stage1_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        evo_str = f" [HARNESS UPGRADED -> v{evolved_to[-1]}!]" if evolved_to else ""
        flag_str = f" [audit_flags={len(post_audit.findings)}]" if post_audit.findings else ""
        print(
            f"[{offset:2d}/25] S1 DONE | {task_name:30s} | {difficulty:6s} | {profile.tier:14s} | "
            f"turns={total_turns:2d} | {wall_s:5.1f}s | h={harness_ver_start}{evo_str}{flag_str}",
            flush=True,
        )

    print(
        f"\n=== Stage 1 Complete (25 workspaces snapshotted, review_packet.json ready, 0 pytest leaks) "
        f"| Current Harness: v{store.current_version()} ===",
        flush=True,
    )
    return 0


def run_stage_review(args: argparse.Namespace) -> int:
    state_dir = (PROJECT_ROOT / args.state_dir).resolve()
    runs_dir = (PROJECT_ROOT / args.runs_dir).resolve()
    reviews_path = (PROJECT_ROOT / args.reviews_file).resolve()
    reviews: dict[str, str] = json.loads(reviews_path.read_text(encoding="utf-8"))

    store = QuorumStore(state_dir)
    tcfg = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg, timeout=240.0)
    review_log = runs_dir / "stage2_frontier_review.jsonl"

    print(
        f"=== Stage 2 (Interactive Frontier Review Chunk 2 on {len(reviews)} flagged tasks) "
        f"| Active Harness: v{store.current_version()} ===",
        flush=True,
    )
    for idx, (task_name, review_note) in enumerate(reviews.items(), 1):
        tdir = TB_ROOT / task_name
        meta = yaml.safe_load((tdir / "task.yaml").read_text(encoding="utf-8"))
        raw_instr = str(meta.get("instruction") or "").strip()
        task_run_dir = runs_dir / task_name
        app_dir = task_run_dir / "app"
        mapped_instr = raw_instr.replace("/app", str(app_dir))
        mapped_note = review_note.replace("/app", str(app_dir))

        worker = QwenCodingWorker(backend, store.active_harness_dir)
        t0 = time.perf_counter()
        c_rev = CodingChunk(
            chunk_id=f"tb3-{task_name}-frontier-review",
            title=f"Frontier Review Surgical Fix: {task_name}",
            instruction=(
                f"Working directory: `{app_dir}`.\n\n"
                f"## Frontier Orchestrator Post-Chunk Code & Output Review\n{mapped_note}\n\n"
                f"## Original Task Specification\n{mapped_instr}\n\n"
                "Apply the exact fixes requested in the review above, run a concrete `run_cmd` check "
                "confirming the corrected output/behavior, and delete any temporary test scripts."
            ),
            workdir=str(app_dir),
            max_turns=8,
            reasoning_effort="low",
            require_verify_run=True,
            max_tokens=4096,
            max_wall_s=240.0,
            reasoning_schedule={1: ("low", 2048), 2: ("off", 4096)},
            context_compact_tokens=9500,
        )
        res = worker.execute_chunk(c_rev)
        wall_s = round(time.perf_counter() - t0, 2)
        rec = {
            "task_id": task_name,
            "turns": res.turns,
            "tool_calls": res.tool_calls,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "wall_s": wall_s,
            "summary": res.summary[:400],
        }
        with review_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[R {idx:2d}/{len(reviews):2d}] REVIEW DONE | {task_name:30s} | turns={res.turns:2d} | {wall_s:5.1f}s",
            flush=True,
        )
    return 0


def run_stage_grade(args: argparse.Namespace) -> int:
    runs_dir = (PROJECT_ROOT / args.runs_dir).resolve()
    stage1_rows = {
        r["task_id"]: r
        for r in (
            json.loads(ln)
            for ln in (runs_dir / "stage1_worker.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    stage2_rows: dict[str, dict[str, Any]] = {}
    s2_file = runs_dir / "stage2_frontier_review.jsonl"
    if s2_file.is_file():
        for ln in s2_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                stage2_rows[r["task_id"]] = r

    results_file = runs_dir / "results.jsonl"
    out_rows: list[dict[str, Any]] = []
    s1_pass = 0
    s2_pass = 0

    for offset, task_name in enumerate(TBENCH_25_TASKS, 1):
        tdir = TB_ROOT / task_name
        task_run_dir = runs_dir / task_name
        snap_dir = task_run_dir / "app_stage1_snapshot"
        final_dir = task_run_dir / "app"

        # Grade Stage 1 snapshot (pure fh2 v3 worker before Frontier Review)
        p1, out1 = grade_dir_blind(tdir, task_run_dir, snap_dir, "s1")
        # Grade Stage 2 final workspace (if reviewed, else same as Stage 1)
        if task_name in stage2_rows:
            p2, out2 = grade_dir_blind(tdir, task_run_dir, final_dir, "s2")
        else:
            p2, out2 = p1, out1

        s1_pass += int(p1)
        s2_pass += int(p2)
        base_rec = dict(stage1_rows.get(task_name, {}))
        base_rec.update(
            {
                "index": offset,
                "task_id": task_name,
                "stage1_passed": p1,
                "passed": p2,
                "frontier_reviewed": task_name in stage2_rows,
                "review_wall_s": stage2_rows.get(task_name, {}).get("wall_s", 0.0),
                "stage1_pytest_tail": out1[-500:],
                "pytest_tail": out2[-600:],
            }
        )
        out_rows.append(base_rec)
        b1 = "PASS" if p1 else "FAIL"
        b2 = "PASS" if p2 else "FAIL"
        delta = " [RESCUED BY FRONTIER REVIEW!]" if (not p1 and p2) else (" [REGRESSED]" if (p1 and not p2) else "")
        print(
            f"[{offset:2d}/25] S1={b1:4s} -> S2={b2:4s} | {task_name:30s} | diff={base_rec.get('difficulty',''):6s}{delta}",
            flush=True,
        )

    results_file.write_text("\n".join(json.dumps(r) for r in out_rows) + "\n", encoding="utf-8")
    print(
        f"\n=== FINAL `fh2 v3` BLIND GRADE ===\n"
        f"  Stage 1 (`fh2 v3` autonomous worker)         : {s1_pass}/25 ({100.0*s1_pass/25:.1f}%)\n"
        f"  Stage 2 (`fh2 v3` + Frontier Review Chunk 2) : {s2_pass}/25 ({100.0*s2_pass/25:.1f}%)",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=("worker", "review", "grade"))
    ap.add_argument("--state-dir", default=".fh2")
    ap.add_argument("--runs-dir", default="benchmarks/tbench_v3_runs")
    ap.add_argument("--reviews-file", default="benchmarks/frontier_chunk2_reviews_v3.json")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=25)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.stage == "worker":
        return run_stage_worker(args)
    if args.stage == "review":
        return run_stage_review(args)
    return run_stage_grade(args)


if __name__ == "__main__":
    raise SystemExit(main())

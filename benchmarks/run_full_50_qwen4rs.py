#!/usr/bin/env python3
"""Full 50-Project Official Terminal-Bench Runner (`fh2 v3.1`) on Local `qwen4-rs` Server.

Combines ALL 50 verified official Terminal-Bench tasks (`12 Easy + 26 Medium + 12 Hard`):
  - Tasks  1..25: Round-1 Suite (`TBENCH_25_TASKS`)
  - Tasks 26..50: Round-2 Suite (`TBENCH_ROUND2_25_TASKS`)

Applies every optimization learned across our 55+ live runs (`fh2 v3.1`):
  1. Auto-detected `qwen4-rs` Prompt-Tool Adapter (`<tool_call>` unclosed parser + `<tool_response>`).
  2. Evolved `Harness²` (`v7 -> v8 -> v9+`, including `c3` workspace-hygiene memory, `c4` tool guidance,
     `c6` adversarial self-test skill, `c7` deliverable/workspace sanity scripts, and `c8` Stop hooks).
  3. Zero-leakage Carbon architectural blueprints (`carbon_plans_round1_full.json` + `carbon_plans_round2.json`).
  4. KV Prefix-Cache preservation (`context_compact_tokens=9500`, aligned with `qwen4-rs` `prefix_checkpoints`).
  5. Worker Stop Gates (`expected_files` + `require_verify_run=True` + closest-lines `edit_file` diff hint)
     + `fh2 v3.1` unrequested test-binary & scratch-litter Workspace Auditor + surgical auto-rescue Chunk 2.
  6. 100% zero-leakage post-hoc grading via safe-path `python3 -P -m pytest` with `/app` & `/tests` mapped.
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
from fh2.router import route_task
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", default=".fh2")
    ap.add_argument("--runs-dir", default="benchmarks/full_50_qwen4rs")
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
    store = QuorumStore(state_dir)
    tcfg = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg, timeout=180.0)

    selected = FULL_50_TASKS[args.start : args.end]
    print(
        f"=== FULL 50-PROJECT OFFICIAL TERMINAL-BENCH (`fh2 v3.1`) on Local `qwen4-rs` ===\n"
        f"    Range: [{args.start+1}..{args.start+len(selected)}] | Active Harness: v{store.current_version()} "
        f"| prompt_tools_mode={backend.prompt_tools_mode}",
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
        profile = route_task(raw_instr, difficulty=difficulty, category=category)
        expected_paths = extract_deliverable_candidates(
            mapped_instr, app_dir, initial_files=initial_files_set
        )

        harness_start = f"v{store.current_version()}"
        worker = QwenCodingWorker(backend, store.active_harness_dir)
        t0 = time.perf_counter()

        plan_section = ""
        if task_name in all_plans:
            plan_section = (
                f"\n\n## Frontier Orchestrator (Carbon) Execution Plan\n"
                f"{all_plans[task_name].replace('/app', str(app_dir))}"
            )

        orch_instruction = (
            f"Working directory (`{app_dir}`): files = {initial_listing or ['(empty)']}.\n\n"
            f"## Official Task Specification\n{mapped_instr}"
            f"{plan_section}\n\n"
            f"## fh2 v3.1 Execution Contract\n"
            f"1. Turn 1: inspect existing files. Turn 2-3: implement complete working solution in `{app_dir}`.\n"
            f"2. Compile any test binaries into `/tmp/` (never leave unrequested binaries or scratch files inside `{app_dir}`).\n"
            f"3. Run an independent `run_cmd` verification check testing exact output paths, schemas, and edge cases before finishing."
        )

        c1 = CodingChunk(
            chunk_id=f"f50v2-{task_name}-c1",
            title=f"Full50 v3.2: {task_name} ({difficulty}/{profile.tier})",
            instruction=orch_instruction,
            workdir=str(app_dir),
            max_turns=profile.max_turns_chunk1,
            reasoning_effort=profile.reasoning_effort,
            expected_files=[str(p) for p in expected_paths],
            require_verify_run=True,
            max_tokens=profile.max_tokens,
            max_wall_s=480.0,
            reasoning_schedule=profile.reasoning_schedule,
            context_compact_tokens=9500,
        )
        store.archive_chunk(c1, app_dir)
        r1 = worker.execute_chunk(c1)

        # Tunnel-down circuit breaker: stop cleanly if Cloudflare origin returns 530 / unreachable
        if r1.tool_calls == 0 and any(
            tok in (r1.error or "") for tok in ("HTTP Error 530", "HTTP Error 502", "URLError", "nodename")
        ):
            print(
                f"\n[ABORT] Tunnel/server unreachable at [{offset:2d}/50] {task_name}: {r1.error}\n"
                f"        All {len(completed)} prior tasks are safely cached in {results_file}. "
                f"Reconnect tunnel and re-run to resume from [{offset:2d}/50].",
                flush=True,
            )
            return 2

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
            task_name=f"f50-{task_name}",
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
        used_c2 = False

        if audit.needs_followup or "ERROR:" in "\n".join(r1.trajectory.splitlines()[-4:]):
            used_c2 = True
            worker2 = QwenCodingWorker(backend, store.active_harness_dir)
            findings_bullets = "\n".join(f"- {f}" for f in audit.findings) or (
                "- Last command reported an error; inspect and fix cleanly."
            )
            c2 = CodingChunk(
                chunk_id=f"f50v2-{task_name}-c2",
                title=f"Audit fix & verify: {task_name}",
                instruction=(
                    f"Continue in `{app_dir}`.\n\n"
                    f"## Workspace Audit Findings\n{findings_bullets}\n\n"
                    f"## Original Task\n{mapped_instr}\n\n"
                    "Fix every finding above, remove any unrequested scratch/test files or test binaries, "
                    "and run one `run_cmd` check verifying exact outputs."
                ),
                workdir=str(app_dir),
                max_turns=profile.max_turns_chunk2,
                reasoning_effort="low" if profile.tier == "deep_algo" else "off",
                expected_files=[str(p) for p in expected_paths],
                require_verify_run=True,
                max_tokens=3072,
                max_wall_s=240.0,
                reasoning_schedule={1: ("low", 2048), 2: ("off", 3072)},
                context_compact_tokens=9500,
            )
            r2 = worker2.execute_chunk(c2)
            total_turns += r2.turns
            total_tools += r2.tool_calls
            last_traj = r2.trajectory
            last_summary = r2.summary

        wall_s = round(time.perf_counter() - t0, 2)

        # Save zero-leakage review packet before grading
        pkt = build_review_packet(
            task_name=task_name,
            difficulty=difficulty,
            category=category,
            raw_instr=raw_instr,
            app_dir=app_dir,
            initial_files=initial_files_set,
            expected_paths=expected_paths,
            audit_dict=audit.to_dict(),
            trajectory=last_traj,
            summary=last_summary,
            turns=total_turns,
            wall_s=wall_s,
        )
        (task_run_dir / "review_packet.json").write_text(json.dumps(pkt, indent=2) + "\n", encoding="utf-8")

        # Post-hoc blind external pytest grading
        passed, pout = grade_dir_blind(tdir, task_run_dir, app_dir, "f50")

        rec = {
            "index": offset,
            "task_id": task_name,
            "suite": "round1" if offset <= 25 else "round2",
            "difficulty": difficulty,
            "category": category,
            "router_tier": profile.tier,
            "passed": passed,
            "harness_start": harness_start,
            "harness_end": f"v{store.current_version()}",
            "evolved_versions": evolved_to,
            "used_followup_chunk": used_c2,
            "turns": total_turns,
            "tool_calls": total_tools,
            "wall_s": wall_s,
            "votes_cast": len(votes),
            "pytest_tail": pout[-600:],
        }
        with results_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        completed[task_name] = rec

        done_n = len(completed)
        pass_n = sum(1 for r in completed.values() if r["passed"])
        badge = "PASS" if passed else "FAIL"
        evo_str = f" [HARNESS UPGRADED -> v{evolved_to[-1]}!]" if evolved_to else ""
        print(
            f"[{offset:2d}/50] {badge:4s} | {task_name:33s} | {difficulty:6s} | "
            f"turns={total_turns:2d} | tc={total_tools:2d} | {wall_s:5.1f}s | "
            f"run={pass_n}/{done_n} ({100.0*pass_n/done_n:4.1f}%) | h={harness_start}{evo_str}",
            flush=True,
        )

    all_recs = [json.loads(l) for l in results_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    n_pass = sum(1 for r in all_recs if r["passed"])
    print(
        f"\n=== FULL 50-PROJECT (`fh2 v3.1` on Local `qwen4-rs`) COMPLETE ===\n"
        f"    SCORE: {n_pass}/{len(all_recs)} PASSED ({100.0*n_pass/max(1,len(all_recs)):.1f}%) "
        f"| Final Harness: v{store.current_version()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

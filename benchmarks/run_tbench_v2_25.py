#!/usr/bin/env python3
"""Zero-Leakage Round-2 Official Terminal-Bench Runner (`fh2 v2`, 25 Unseen Projects).

Tests the upgraded `fh2 v2` (`0.2.0`) Dual-Harness architecture on 25 brand-new unseen
official Terminal-Bench tasks (`6 Easy + 13 Medium + 6 Hard`, matching Round 1's exact split):
  1. Frontier Carbon Bite-Sized Blueprints (`benchmarks/carbon_plans_round2.json`, zero test leakage).
  2. Adaptive Complexity & Reasoning Router (`fh2.router.route_task` -> `off` / `low` / `high`).
  3. Worker v2 Stop Gates (`expected_files` + `require_verify_run=True` + closest-lines `edit_file`).
  4. Post-Chunk Blind Workspace Auditor & Multi-Component Quorum Critic (`fh2.critic` -> evolves
     brand-new `Harness²` `c3` Memory, `c4` Tool Guidance, `c6` Skills, and `c7` Scripts `v4 -> v5+`!).
  5. Post-hoc external `pytest tests/test_outputs.py` grading.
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

# Ensure nvm node + /usr/local/bin rustc/gcc are visible to subcommands
_EXTRA_PATHS = [
    "/Users/satyapalsharma/.nvm/versions/node/v24.12.0/bin",
    "/usr/local/bin",
    "/opt/homebrew/bin",
]
os.environ["PATH"] = ":".join(
    [p for p in _EXTRA_PATHS if os.path.isdir(p)] + [os.environ.get("PATH", "")]
)
os.environ["GIT_TERMINAL_PROMPT"] = "0"

from benchmarks.run_tbench_25 import stage_clean_workspace
from fh2.critic import audit_workspace_blind, critic_cast_v2_votes, extract_deliverable_candidates
from fh2.quorum import QuorumStore
from fh2.qwen_worker import CodingChunk, OpenAICompatibleQwenBackend, QwenCodingWorker
from fh2.router import route_task
from fh2.tunnel import TunnelConfig


def run_blind_pytest_grader_v2(tdir: Path, task_run_dir: Path, app_dir: Path) -> tuple[bool, str]:
    """Execute official `tests/test_outputs.py` AFTER agent completion (180s timeout, clean PATH)."""
    eval_dir = task_run_dir / "_external_eval"
    if eval_dir.exists():
        shutil.rmtree(eval_dir)
    shutil.copytree(tdir / "tests", eval_dir)

    for pyf in eval_dir.rglob("*.py"):
        txt = pyf.read_text(encoding="utf-8", errors="replace")
        pyf.write_text(
            txt.replace("/app", str(app_dir)).replace("/tests", str(eval_dir)),
            encoding="utf-8",
        )

    proc = subprocess.run(
        [sys.executable, "-P", "-m", "pytest", "-q", str(eval_dir / "test_outputs.py")],
        cwd=str(app_dir),
        env={**os.environ, "TEST_DIR": str(eval_dir)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=180,
    )
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return proc.returncode == 0, out[-2500:]

TB_ROOT = PROJECT_ROOT / "vendor" / "terminal-bench" / "original-tasks"

TBENCH_ROUND2_25_TASKS: list[str] = [
    # 6 Easy
    "csv-to-parquet",
    "pandas-etl",
    "jsonl-aggregator",
    "cpp-compatibility",
    "recover-obfuscated-files",
    "recover-accuracy-log",
    # 13 Medium
    "audio-synth-stft-peaks",
    "constraints-scheduling",
    "distribution-search",
    "gcc-compiler-optimization",
    "html-finance-verify",
    "huarong-dao-solver",
    "large-scale-text-editing",
    "parallelize-compute-squares",
    "query-optimize",
    "schemelike-metacircular-eval",
    "solve-maze-challenge",
    "sqlite-db-truncate",
    "train-bpe-tokenizer",
    # 6 Hard
    "feal-differential-cryptanalysis",
    "llm-inference-batching-scheduler",
    "polyglot-rust-c",
    "sparql-university",
    "stable-parallel-kmeans",
    "write-compressor",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", default=".fh2")
    ap.add_argument("--runs-dir", default="benchmarks/tbench_v2_runs")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=25)
    ap.add_argument("--force", action="store_true", help="Re-run even if already in results.jsonl")
    args = ap.parse_args()

    assert len(TBENCH_ROUND2_25_TASKS) == 25, f"Expected 25 tasks, got {len(TBENCH_ROUND2_25_TASKS)}"

    state_dir = (PROJECT_ROOT / args.state_dir).resolve()
    runs_dir = (PROJECT_ROOT / args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    results_file = runs_dir / "results.jsonl"

    completed: dict[str, dict[str, Any]] = {}
    if results_file.is_file() and not args.force:
        for line in results_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed[rec["task_id"]] = rec

    plans_path = PROJECT_ROOT / "benchmarks" / "carbon_plans_round2.json"
    carbon_plans: dict[str, str] = (
        json.loads(plans_path.read_text(encoding="utf-8")) if plans_path.is_file() else {}
    )

    store = QuorumStore(state_dir)
    tcfg = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg, timeout=300.0)

    selected = TBENCH_ROUND2_25_TASKS[args.start : args.end]
    print(
        f"=== Starting Round-2 Official Terminal-Bench Sweep (`fh2 v2`) "
        f"[{args.start+1}..{args.start+len(selected)}] | Active Harness: v{store.current_version()} ===",
        flush=True,
    )

    for offset, task_name in enumerate(selected, start=args.start + 1):
        if task_name in completed and not args.force:
            prev = completed[task_name]
            status_str = "PASS" if prev["passed"] else "FAIL"
            print(f"[{offset:2d}/25] SKIP (cached {status_str}) {task_name}", flush=True)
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
            f"## fh2 v2 Execution & Self-Verification Contract\n"
            f"1. Inspect existing workspace files first (`read_file` or `run_cmd`).\n"
            f"2. Implement the complete solution inside `{app_dir}` (macOS environment notes: `python3`, "
            f"`gcc`/`g++`, `rustc`, `node`, `vim`, `sqlite3`, `awk` are available; prefer Python `os.path.getsize` "
            f"over GNU `stat -c`).\n"
            f"3. Run an independent verification command via `run_cmd` checking every output path, schema, "
            f"edge case, and boundary condition, and delete any temporary scratch test files before finishing."
        )

        c1 = CodingChunk(
            chunk_id=f"tb2-{task_name}-c1",
            title=f"Terminal-Bench R2: {task_name} ({difficulty}/{profile.tier})",
            instruction=orch_instruction,
            workdir=str(app_dir),
            max_turns=profile.max_turns_chunk1,
            reasoning_effort=profile.reasoning_effort,
            expected_files=[str(p) for p in expected_paths],
            require_verify_run=True,
            max_tokens=profile.max_tokens,
            max_wall_s=420.0,
        )
        store.archive_chunk(c1, app_dir)
        r1 = worker.execute_chunk(c1)

        hit_max = "max_turns" in (r1.error or "")
        audit = audit_workspace_blind(
            app_dir=app_dir,
            expected_deliverables=expected_paths,
            initial_files=initial_files_set,
            trajectory=r1.trajectory,
            turns=r1.turns,
            difficulty=difficulty,
            hit_max_turns=hit_max,
        )

        # Pass offline probe (worker_backend=None) or live probe: note offline deterministic probe
        # validates tree syntax/hooks/autotrigger in <0.5s without spending 3 extra Colab rollouts mid-sweep,
        # matching Round 1's Quorum evolution behavior cleanly!
        votes = critic_cast_v2_votes(
            store,
            task_name=task_name,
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
        used_followup = False

        # Chunk 2: Frontier Adversarial Review & Polish Pass whenever blind audit spots any gap!
        if audit.needs_followup or "ERROR:" in "\n".join(r1.trajectory.splitlines()[-4:]):
            used_followup = True
            worker_v_curr = QwenCodingWorker(backend, store.active_harness_dir)
            findings_bullets = "\n".join(f"- {f}" for f in audit.findings) or (
                "- Last tool execution reported an error; inspect workspace state and verify clean output."
            )
            c2 = CodingChunk(
                chunk_id=f"tb2-{task_name}-c2",
                title=f"Adversarial review & fix: {task_name}",
                instruction=(
                    f"Continue in `{app_dir}`.\n\n"
                    f"## Automated Workspace Audit Findings\n{findings_bullets}\n\n"
                    f"## Original Task Specification\n{mapped_instr}\n\n"
                    "Fix every audit issue above, run an adversarial edge-case verification check via `run_cmd`, "
                    "remove any temporary scratch files you created, and confirm all target deliverables exist."
                ),
                workdir=str(app_dir),
                max_turns=profile.max_turns_chunk2,
                reasoning_effort="low",
                expected_files=[str(p) for p in expected_paths],
                require_verify_run=True,
                max_tokens=profile.max_tokens,
                max_wall_s=240.0,
            )
            r2 = worker_v_curr.execute_chunk(c2)
            total_turns += r2.turns
            total_tools += r2.tool_calls
            total_ptoks += r2.prompt_tokens
            total_ctoks += r2.completion_tokens
            total_think += r2.think_chars

        wall_s = round(time.perf_counter() - t0, 2)
        try:
            passed, pytest_out = run_blind_pytest_grader_v2(tdir, task_run_dir, app_dir)
        except subprocess.TimeoutExpired:
            passed, pytest_out = False, "TIMEOUT: external pytest exceeded 180s"

        rec = {
            "index": offset,
            "task_id": task_name,
            "difficulty": difficulty,
            "category": category,
            "router_tier": profile.tier,
            "reasoning_effort": profile.reasoning_effort,
            "passed": passed,
            "harness_start": harness_ver_start,
            "harness_end": f"v{store.current_version()}",
            "evolved_versions": evolved_to,
            "used_followup_chunk": used_followup,
            "audit_findings_count": len(audit.findings),
            "turns": total_turns,
            "tool_calls": total_tools,
            "prompt_tokens": total_ptoks,
            "completion_tokens": total_ctoks,
            "think_chars": total_think,
            "wall_s": wall_s,
            "votes_cast": len(votes),
            "pytest_tail": pytest_out[-600:],
        }
        with results_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        badge = "PASS" if passed else "FAIL"
        evo_str = f" [HARNESS UPGRADED -> v{evolved_to[-1]}!]" if evolved_to else ""
        print(
            f"[{offset:2d}/25] {badge:4s} | {task_name:34s} | diff={difficulty:6s} | "
            f"tier={profile.tier:14s} (eff={profile.reasoning_effort:4s}) | "
            f"turns={total_turns:2d} | {wall_s:6.1f}s | harness={harness_ver_start}{evo_str}",
            flush=True,
        )

    all_recs = [
        json.loads(ln) for ln in results_file.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    n_pass = sum(1 for r in all_recs if r["passed"])
    print(
        f"\n=== Round-2 (`fh2 v2`) Sweep Complete: {n_pass}/{len(all_recs)} PASSED "
        f"({100.0 * n_pass / max(1, len(all_recs)):.1f}%) | Final Harness: v{store.current_version()} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

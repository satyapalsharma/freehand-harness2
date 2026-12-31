#!/usr/bin/env python3
"""Zero-Leakage 25-Task Official Terminal-Bench Runner for FreeHand x Harness² (`fh2`).

Integrity guarantees:
  1. Stages ONLY starting files from `Dockerfile` into `<run_root>/<task_id>/app/`.
  2. NEVER copies or reads `solution.*` or `tests/test_outputs.py` during task solving.
  3. Maps `/app` -> `<run_root>/<task_id>/app` in `task.yaml` instruction and external grader.
  4. Orchestrator Critic uses ONLY observable trajectory telemetry & `task.yaml` deliverable paths
     to cast Quorum votes (`> 3` votes -> live `Harness²` `Propose-Probe-Compose` upgrade) and
     optionally dispatch 1 targeted follow-up chunk when Chunk 1 times out or leaves missing files.
  5. Grades strictly with official `pytest tests/test_outputs.py` AFTER the agent finishes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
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

from fh2.quorum import QuorumStore
from fh2.qwen_worker import CodingChunk, OpenAICompatibleQwenBackend, QwenCodingWorker
from fh2.tunnel import TunnelConfig

TB_ROOT = PROJECT_ROOT / "vendor" / "terminal-bench" / "original-tasks"

TBENCH_25_TASKS: list[str] = [
    # Batch 1 (Tasks 1-12): 3 Easy, 6 Medium, 3 Hard
    "analyze-access-logs",
    "fix-permissions",
    "assign-seats",
    "git-leak-recovery",
    "regex-log",
    "ode-solver-rk4",
    "openssl-selfsigned-cert",
    "merge-diff-arc-agi-task",
    "polyglot-c-py",
    "cancel-async-tasks",
    "organization-json-generator",
    "dna-assembly",
    # Batch 2 (Tasks 13-25): 3 Easy, 7 Medium, 3 Hard
    "bank-trans-filter",
    "heterogeneous-dates",
    "log-summary",
    "modernize-scientific-stack",
    "puzzle-solver",
    "raman-fitting",
    "weighted-max-sat-solver",
    "db-wal-recovery",
    "gcode-to-text",
    "vertex-solver",
    "circuit-fibsqrt",
    "model-extraction-relu-logits",
    "feal-linear-cryptanalysis",
]


def stage_clean_workspace(tdir: Path, app_dir: Path) -> None:
    """Reproduce Dockerfile COPY/WORKDIR/RUN setup inside `app_dir`, excluding solutions & tests."""
    if app_dir.exists():
        shutil.rmtree(app_dir)
    app_dir.mkdir(parents=True, exist_ok=True)
    df = (tdir / "Dockerfile").read_text(encoding="utf-8", errors="replace")
    # Preserve multi-line heredoc RUN blocks while collapsing backslash continuations
    df_joined = re.sub(r"\\\s*\n", " ", df)
    lines = df_joined.splitlines()
    merged_blocks: list[str] = []
    idx = 0
    while idx < len(lines):
        ln = lines[idx]
        m_hd = re.search(r"<<['\"]?([A-Za-z0-9_]+)['\"]?\s*$", ln.strip())
        if m_hd and ln.strip().upper().startswith("RUN "):
            delim = m_hd.group(1)
            block = [ln.strip()]
            idx += 1
            while idx < len(lines):
                block.append(lines[idx])
                if lines[idx].strip() == delim:
                    break
                idx += 1
            merged_blocks.append("\n".join(block))
        else:
            merged_blocks.append(ln.strip())
        idx += 1

    cur_workdir = app_dir

    for ln in merged_blocks:
        if not ln or ln.startswith("#"):
            continue
        up = ln.upper()
        if up.startswith("WORKDIR "):
            target = ln.split(None, 1)[1].strip()
            if target in ("/app", "/app/"):
                cur_workdir = app_dir
            elif target.startswith("/app/"):
                cur_workdir = app_dir / target[5:]
                cur_workdir.mkdir(parents=True, exist_ok=True)
        elif up.startswith("COPY "):
            parts = [p for p in shlex.split(ln)[1:] if not p.startswith("--")]
            if len(parts) < 2:
                continue
            srcs, dst_raw = parts[:-1], parts[-1]
            if dst_raw in (".", "./", "/app", "/app/"):
                dst_base = cur_workdir if dst_raw in (".", "./") else app_dir
                dst_is_dir = True
            elif dst_raw.startswith("/app/"):
                rel = dst_raw[5:]
                dst_base = app_dir / rel.rstrip("/")
                dst_is_dir = dst_raw.endswith("/") or len(srcs) > 1
            else:
                dst_base = cur_workdir / dst_raw.rstrip("/")
                dst_is_dir = dst_raw.endswith("/") or len(srcs) > 1

            for s in srcs:
                s_clean = s.rstrip("/")
                if s_clean in (".", "./"):
                    for item in tdir.iterdir():
                        if item.name in ("Dockerfile", "task.yaml", "tests") or item.name.startswith(
                            ("solution.", "docker-compose", "run-tests")
                        ):
                            continue
                        target_p = dst_base / item.name
                        if item.is_dir():
                            shutil.copytree(item, target_p, dirs_exist_ok=True)
                        else:
                            target_p.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(item, target_p)
                    continue
                sp = tdir / s_clean
                if sp.is_dir():
                    shutil.copytree(sp, dst_base, dirs_exist_ok=True)
                elif sp.is_file():
                    if dst_is_dir or dst_base.is_dir():
                        dst_base.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(sp, dst_base / sp.name)
                    else:
                        dst_base.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(sp, dst_base)
        elif up.startswith("RUN "):
            cmd = ln[4:].strip()
            if any(
                k in cmd
                for k in ("apt-get", "apt ", "pip ", "pip3 ", "conda", "uv ", "tb-canary", "asciinema", "tmux")
            ):
                continue
            cmd_mapped = cmd.replace("/app", str(app_dir))
            subprocess.run(
                cmd_mapped,
                shell=True,
                cwd=str(cur_workdir),
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )


def extract_mentioned_paths(mapped_instruction: str, app_dir: Path) -> list[Path]:
    """Extract explicit output file paths inside `app_dir` mentioned in the public instruction."""
    prefix = re.escape(str(app_dir))
    matches = re.findall(rf"{prefix}/[A-Za-z0-9_./\-]+", mapped_instruction)
    cleaned: list[Path] = []
    for m in matches:
        p = Path(m.rstrip(".,;:)'\"`"))
        if p not in cleaned:
            cleaned.append(p)
    return cleaned


def run_blind_pytest_grader(tdir: Path, task_run_dir: Path, app_dir: Path) -> tuple[bool, str]:
    """Execute official `tests/test_outputs.py` AFTER agent completion (outside `app_dir`)."""
    eval_dir = task_run_dir / "_external_eval"
    if eval_dir.exists():
        shutil.rmtree(eval_dir)
    shutil.copytree(tdir / "tests", eval_dir)

    for pyf in eval_dir.rglob("*.py"):
        txt = pyf.read_text(encoding="utf-8", errors="replace")
        pyf.write_text(txt.replace("/app", str(app_dir)), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(eval_dir / "test_outputs.py")],
        cwd=str(app_dir),
        env={**os.environ, "TEST_DIR": str(eval_dir)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return proc.returncode == 0, out[-2000:]


def orchestrator_critic_and_vote(
    store: QuorumStore,
    task_name: str,
    res_trajectory: str,
    hit_max_turns: bool,
    missing_paths: list[Path],
) -> list[dict[str, Any]]:
    """Blind Orchestrator Critic: votes on Harness² improvements from observable trajectory signals."""
    votes_cast: list[dict[str, Any]] = []

    if "run_cmd(" not in res_trajectory:
        v = store.cast_vote(
            component="guardrails",
            feature="mandatory_self_verification_before_stop",
            chunk_id=f"tb-{task_name}",
            voter_model="gemini-4-carbon",
            worker_backend=None,
            proposal=(
                "Always run at least one `run_cmd` verification check inspecting generated output files, "
                "permissions, formatting, and edge cases before sending your final reply."
            ),
        )
        votes_cast.append(v.to_dict())

    if "`old_text` not found" in res_trajectory or "matched" in res_trajectory and "ERROR: `old_text`" in res_trajectory:
        v = store.cast_vote(
            component="tool_guidance",
            feature="read_exact_lines_before_edit_or_write",
            chunk_id=f"tb-{task_name}",
            voter_model="gemini-4-carbon",
            worker_backend=None,
            proposal=(
                "When `edit_file` fails or when rewriting >50% of a script under 200 lines, use `write_file` "
                "with complete verified contents instead of repeated failing `edit_file` guesses."
            ),
        )
        votes_cast.append(v.to_dict())

    if hit_max_turns:
        v = store.cast_vote(
            component="system_prompt",
            feature="concise_plan_then_batch_actions",
            chunk_id=f"tb-{task_name}",
            voter_model="gemini-4-carbon",
            worker_backend=None,
            proposal=(
                "Execute within 4-6 turns: Turn 1 inspect workspace (`run_cmd` ls/head or `read_file`), "
                "Turn 2-3 write complete solution, Turn 4 test and verify all output format requirements."
            ),
        )
        votes_cast.append(v.to_dict())

    if missing_paths:
        v = store.cast_vote(
            component="guardrails",
            feature="check_deliverable_paths_exist_before_stop",
            chunk_id=f"tb-{task_name}",
            voter_model="gemini-4-carbon",
            worker_backend=None,
            proposal=(
                "Before finishing, verify with `ls -la` that every exact file path, filename, and permission "
                "requested in the task specification exists at the exact target path and is non-empty."
            ),
        )
        votes_cast.append(v.to_dict())

    return votes_cast


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", default=".fh2")
    ap.add_argument("--runs-dir", default="benchmarks/tbench_runs")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=25)
    ap.add_argument("--force", action="store_true", help="Re-run even if already in results.jsonl")
    args = ap.parse_args()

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

    store = QuorumStore(state_dir)
    tcfg = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tcfg, timeout=240.0)

    selected = TBENCH_25_TASKS[args.start : args.end]
    print(
        f"=== Starting Official Terminal-Bench Sweep [{args.start+1}..{args.start+len(selected)}] "
        f"| Active Harness: v{store.current_version()} ===",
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
        initial_listing = sorted(
            str(p.relative_to(app_dir)) for p in app_dir.rglob("*") if ".git" not in p.parts
        )[:30]

        harness_ver_start = f"v{store.current_version()}"
        worker = QwenCodingWorker(backend, store.active_harness_dir)
        t0 = time.perf_counter()

        carbon_plans: dict[str, str] = {}
        plans_path = PROJECT_ROOT / "benchmarks" / "carbon_plans_batch2.json"
        if plans_path.is_file():
            carbon_plans = json.loads(plans_path.read_text(encoding="utf-8"))
        plan_section = ""
        if task_name in carbon_plans:
            plan_section = (
                f"\n\n## Frontier Orchestrator (Carbon) Bite-Sized Execution Blueprint\n"
                f"{carbon_plans[task_name].replace('/app', str(app_dir))}"
            )

        # Chunk 1: Primary execution with Frontier Orchestrator structural framing (zero test leakage!)
        orch_instruction = (
            f"Working directory (`{app_dir}`): initial files = {initial_listing or ['(empty directory)']}.\n\n"
            f"## Official Task Specification\n{mapped_instr}"
            f"{plan_section}\n\n"
            f"## Execution Contract\n"
            f"1. Inspect any existing files in `{app_dir}` first.\n"
            f"2. Implement the complete solution cleanly inside `{app_dir}` (note: on macOS use `python3`, "
            f"`gcc -O3` for C acceleration when needed, portable POSIX flags, and installed packages).\n"
            f"3. Run self-checks via `run_cmd` to verify exact output paths, schemas, edge cases, and exit codes."
        )

        c1 = CodingChunk(
            chunk_id=f"tb-{task_name}-c1",
            title=f"Terminal-Bench: {task_name} ({difficulty})",
            instruction=orch_instruction,
            workdir=str(app_dir),
            max_turns=12,
            reasoning_effort="off",
        )
        store.archive_chunk(c1, app_dir)
        r1 = worker.execute_chunk(c1)

        expected_paths = extract_mentioned_paths(mapped_instr, app_dir)
        missing = [p for p in expected_paths if "." in p.name and not p.exists()]
        hit_max = "max_turns" in (r1.error or "")

        votes = orchestrator_critic_and_vote(
            store, task_name, r1.trajectory, hit_max_turns=hit_max, missing_paths=missing
        )
        evolved_to = [v["new_version"] for v in votes if v.get("merged")]

        total_turns = r1.turns
        total_tools = r1.tool_calls
        total_ptoks = r1.prompt_tokens
        total_ctoks = r1.completion_tokens
        used_rescue = False

        # Chunk 2 (Blind Orchestrator Rescue): ONLY if observable max_turns or missing explicit output path
        if hit_max or missing or "ERROR:" in r1.trajectory.splitlines()[-3:]:
            used_rescue = True
            worker_v_curr = QwenCodingWorker(backend, store.active_harness_dir)
            gap_note = []
            if hit_max:
                gap_note.append("Chunk 1 reached max_turns before sending a final verified summary.")
            if missing:
                gap_note.append("Expected path(s) from task spec not yet created: " + ", ".join(str(p) for p in missing))
            c2 = CodingChunk(
                chunk_id=f"tb-{task_name}-c2",
                title=f"Finalize & verify {task_name}",
                instruction=(
                    f"Continue in `{app_dir}`.\n"
                    + "\n".join(gap_note)
                    + f"\n\nOriginal specification:\n{mapped_instr}\n\n"
                    "Inspect current state in workspace, fix any incomplete output or error, and verify via `run_cmd`."
                ),
                workdir=str(app_dir),
                max_turns=8,
                reasoning_effort="low" if difficulty == "hard" else "off",
            )
            r2 = worker_v_curr.execute_chunk(c2)
            total_turns += r2.turns
            total_tools += r2.tool_calls
            total_ptoks += r2.prompt_tokens
            total_ctoks += r2.completion_tokens

        wall_s = round(time.perf_counter() - t0, 2)
        passed, pytest_out = run_blind_pytest_grader(tdir, task_run_dir, app_dir)

        rec = {
            "index": offset,
            "task_id": task_name,
            "difficulty": difficulty,
            "category": category,
            "passed": passed,
            "harness_start": harness_ver_start,
            "harness_end": f"v{store.current_version()}",
            "evolved_versions": evolved_to,
            "used_followup_chunk": used_rescue,
            "turns": total_turns,
            "tool_calls": total_tools,
            "prompt_tokens": total_ptoks,
            "completion_tokens": total_ctoks,
            "wall_s": wall_s,
            "votes_cast": len(votes),
            "pytest_tail": pytest_out[-500:],
        }
        with results_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        badge = "PASS" if passed else "FAIL"
        evo_str = f" [HARNESS UPGRADED -> v{evolved_to[-1]}!]" if evolved_to else ""
        print(
            f"[{offset:2d}/25] {badge:4s} | {task_name:34s} | diff={difficulty:6s} | "
            f"turns={total_turns:2d} | {wall_s:6.1f}s | harness={harness_ver_start}{evo_str}",
            flush=True,
        )

    all_recs = [
        json.loads(ln) for ln in results_file.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    n_pass = sum(1 for r in all_recs if r["passed"])
    print(
        f"\n=== Sweep Progress: {n_pass}/{len(all_recs)} PASSED "
        f"({100.0 * n_pass / max(1, len(all_recs)):.1f}%) | Current Harness: v{store.current_version()} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

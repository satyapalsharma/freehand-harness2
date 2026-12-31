"""Zero-Leakage Frontier Workspace Auditor & Multi-Component Quorum Critic (`fh2 v2`).

Addresses the core Round-1 failure modes WITHOUT ever touching `solution.*` or `tests/`:
  1. Detects missing or 0-byte deliverable files (both `/app/...` paths and backticked filenames).
  2. Validates generated `.json`, `.py`, and `.csv` deliverables for syntax/parse errors.
  3. Detects untracked scratch/test litter inside `.git` repositories (which breaks repo checksums).
  4. Detects untested last-minute edits (`edit_file`/`write_file` after the last `run_cmd`) and
     premature stops (`<= 3` turns on medium/hard tasks).
  5. Casts multi-component `Harness²` Quorum votes (`c3` Memory, `c4` Tool Guidance, `c6` Skills,
     `c7` Scripts, `c8` Hooks) with executable patch payloads so `> 3` votes evolve new capabilities.
"""

from __future__ import annotations

import ast
import csv
import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .quorum import QuorumStore
from .qwen_worker import ChatBackend

SCRATCH_NAME_RE = re.compile(
    r"^(?:tmp[_.\-]|temp[_.\-]|scratch[_.\-]|_test_|test_tmp|debug_|\.fh2_harness|__pycache__)",
    re.IGNORECASE,
)

WORKSPACE_SANITY_SCRIPT = '''"""Deterministic c7 workspace sanity inspector for JSON, Python, and empty files."""
import ast
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
issues = []
for p in sorted(root.rglob("*")):
    if not p.is_file():
        continue
    if any(part.startswith(".") or part == "__pycache__" for part in p.parts):
        continue
    if p.suffix == ".py":
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as exc:
            issues.append(f"PYTHON_SYNTAX_ERROR: {p}:L{exc.lineno}: {exc.msg}")
    elif p.suffix == ".json":
        try:
            raw = p.read_text(encoding="utf-8").strip()
            if not raw:
                issues.append(f"EMPTY_JSON: {p}")
            else:
                json.loads(raw)
        except Exception as exc:
            issues.append(f"INVALID_JSON: {p}: {exc}")

if issues:
    print("WORKSPACE_ISSUES:\\n" + "\\n".join(issues))
    raise SystemExit(1)
print("WORKSPACE_SANITY_OK")
'''

DELIVERABLE_AUDIT_SCRIPT = '''"""Deterministic c7 deliverable auditor: checks file existence, size, permissions, and line count."""
import os
import pathlib
import sys

paths = [pathlib.Path(arg) for arg in sys.argv[1:]]
missing = []
for p in paths:
    if not p.exists():
        missing.append(f"MISSING: {p}")
    elif p.is_file() and p.stat().st_size == 0:
        missing.append(f"EMPTY_0_BYTES: {p}")
    else:
        mode = oct(p.stat().st_mode & 0o777)
        size = p.stat().st_size if p.is_file() else -1
        print(f"OK: {p} (size={size}, mode={mode})")

if missing:
    print("\\n".join(missing))
    raise SystemExit(1)
'''

ADVERSARIAL_SELF_TEST_SKILL = """---
name: adversarial_self_test
description: verifying medium or hard algorithmic, data-processing, or concurrent code before finishing
---
1. Re-read every explicit requirement, output path, column header, sort tie-breaker, rounding rule, and edge case in the task specification.
2. Run an independent verification command via `run_cmd` testing boundary inputs (empty/minimal input, duplicates, negative/zero values, formatting/whitespace, and concurrency limits).
3. Inspect the actual deliverable file(s) on disk (`ls -la`, `head`, `tail`, `wc -l`, or `python3 -m json.tool`).
4. Remove any temporary scratch or ad-hoc test files you created so the workspace and `git status` remain completely clean.
"""


@dataclass
class WorkspaceAudit:
    needs_followup: bool
    findings: list[str] = field(default_factory=list)
    missing_deliverables: list[str] = field(default_factory=list)
    empty_deliverables: list[str] = field(default_factory=list)
    malformed_files: list[str] = field(default_factory=list)
    git_untracked_litter: list[str] = field(default_factory=list)
    suspicious_fast_stop: bool = False
    untested_last_edit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_deliverable_candidates(
    mapped_instruction: str,
    app_dir: Path,
    initial_files: set[str] | None = None,
) -> list[Path]:
    """Extract likely target deliverable paths mentioned in the public instruction (zero leakage)."""
    init = initial_files or set()
    candidates: list[Path] = []
    prefix = re.escape(str(app_dir))

    # 1. Explicit `<app_dir>/path` references
    for raw in re.findall(rf"{prefix}/[A-Za-z0-9_./\-]+", mapped_instruction):
        cleaned = raw.rstrip(".,;:)'\"`]")
        if not cleaned or cleaned.endswith("/"):
            continue
        p = Path(cleaned)
        try:
            rel = str(p.relative_to(app_dir))
        except ValueError:
            continue
        # Skip directories or wildcards or pre-existing input data files (unless instruction says modify/overwrite)
        if "*" in rel:
            continue
        if rel in init and not re.search(
            rf"(?:update|modify|fix|edit|overwrite|replace)\s+[^\n]*{re.escape(p.name)}",
            mapped_instruction,
            re.IGNORECASE,
        ):
            continue
        if p not in candidates:
            candidates.append(p)

    # 2. Relative filenames explicitly paired with output creation phrases, e.g.:
    #    "save ... to `report.json`", "create a file named `output.txt`", "write ... into results.csv"
    rel_patterns = (
        r"(?:save[d]?|write|written|output|export|store[d]?)\s+(?:[^\n.]{0,45}?\s+)?(?:to|in|into|as)\s+[`'\"]?([A-Za-z0-9_][A-Za-z0-9_./\-]*\.[A-Za-z0-9]{1,8})[`'\"]?",
        r"(?:create|generate|produce)\s+(?:a\s+|an\s+|the\s+)?(?:new\s+)?(?:file|script|report|json|csv|binary|executable)?\s*(?:named|called)?\s*[`'\"]?([A-Za-z0-9_][A-Za-z0-9_./\-]*\.[A-Za-z0-9]{1,8})[`'\"]?",
    )
    ignore_names = {
        "task.yaml",
        "dockerfile",
        "readme.md",
        "requirements.txt",
        "package.json",
        "pyproject.toml",
        "e.g.",
        "i.e.",
    }
    for pat in rel_patterns:
        for m in re.finditer(pat, mapped_instruction, re.IGNORECASE):
            fname = m.group(1).strip().rstrip(".,;:)'\"`")
            if (
                not fname
                or fname.lower() in ignore_names
                or fname.startswith(("http", "www.", "/"))
                or ".." in fname
            ):
                continue
            if fname in init:
                continue
            p = (app_dir / fname).resolve()
            if app_dir.resolve() in p.parents and p not in candidates:
                candidates.append(p)

    return candidates


def _last_edit_was_untested(trajectory: str) -> bool:
    """Return True if an `edit_file` or `write_file` occurred AFTER the last `run_cmd` in trajectory."""
    actions = re.findall(r"^\[ACTION\]\s+([a-zA-Z0-9_]+)\(", trajectory, flags=re.MULTILINE)
    if not actions:
        return False
    last_edit_idx = -1
    last_cmd_idx = -1
    for idx, act in enumerate(actions):
        if act in ("edit_file", "write_file"):
            last_edit_idx = idx
        elif act == "run_cmd":
            last_cmd_idx = idx
    return last_edit_idx > last_cmd_idx


def audit_workspace_blind(
    *,
    app_dir: Path,
    expected_deliverables: list[Path],
    initial_files: set[str],
    trajectory: str,
    turns: int,
    difficulty: str,
    hit_max_turns: bool,
) -> WorkspaceAudit:
    """Inspect workspace strictly against public contract & basic file/git hygiene (zero test leakage)."""
    findings: list[str] = []
    missing: list[str] = []
    empty: list[str] = []
    malformed: list[str] = []
    git_litter: list[str] = []

    if hit_max_turns:
        findings.append("Chunk 1 hit `max_turns` before sending a final verified completion summary.")

    # 1. Deliverable existence & non-empty checks
    for p in expected_deliverables:
        if not p.exists():
            missing.append(str(p))
            findings.append(f"Expected deliverable `{p}` does not exist on disk.")
        elif p.is_file() and p.stat().st_size == 0:
            empty.append(str(p))
            findings.append(f"Expected deliverable `{p}` is empty (0 bytes).")

    # 2. Structural sanity check on created/modified files in app_dir
    for p in sorted(app_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in p.parts):
            continue
        rel = str(p.relative_to(app_dir))
        is_new_or_expected = (rel not in initial_files) or (p in expected_deliverables)
        if not is_new_or_expected:
            continue
        if p.suffix == ".py":
            try:
                ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=rel)
            except SyntaxError as exc:
                malformed.append(f"{rel}:L{exc.lineno}: {exc.msg}")
                findings.append(f"Python syntax error in `{rel}` line {exc.lineno}: {exc.msg}")
        elif p.suffix == ".json":
            try:
                raw = p.read_text(encoding="utf-8", errors="replace").strip()
                if not raw:
                    malformed.append(f"{rel}: empty JSON")
                    findings.append(f"JSON file `{rel}` is empty.")
                else:
                    json.loads(raw)
            except Exception as exc:  # noqa: BLE001
                malformed.append(f"{rel}: {exc}")
                findings.append(f"Invalid JSON syntax in `{rel}`: {exc}")
        elif p.suffix == ".csv" and p in expected_deliverables:
            raw_lines = [
                ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()
            ]
            if not raw_lines:
                malformed.append(f"{rel}: empty CSV")
                findings.append(f"CSV deliverable `{rel}` has 0 non-empty lines.")
            else:
                try:
                    list(csv.reader(raw_lines[:20]))
                except csv.Error as exc:
                    malformed.append(f"{rel}: {exc}")
                    findings.append(f"Malformed CSV formatting in `{rel}`: {exc}")

    # 3. Git working-tree scratch litter check + unrequested temp binaries / __pycache__ in deliverable dirs
    if (app_dir / ".git").exists():
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(app_dir),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("?? "):
                    untracked = line[3:].strip()
                    bname = Path(untracked.rstrip("/")).name
                    if SCRATCH_NAME_RE.search(bname) or bname.endswith(".pyc"):
                        git_litter.append(untracked)
            if git_litter:
                findings.append(
                    "Untracked scratch/cache files left inside git repository (may break repo checksums): "
                    + ", ".join(git_litter)
                )

    # 3b (`fh2 v3.1`): Detect unrequested scratch files or compiled test binaries inside deliverable dirs
    expected_resolved = {p.resolve() for p in expected_deliverables}
    for p in sorted(app_dir.rglob("*")):
        if not p.is_file() or ".git" in p.parts or ".fh2_harness" in p.parts:
            continue
        rel = str(p.relative_to(app_dir))
        if rel in initial_files or p.resolve() in expected_resolved:
            continue
        bname = p.name
        if bname == ".DS_Store" or "__pycache__" in p.parts or SCRATCH_NAME_RE.search(bname):
            git_litter.append(rel)
            findings.append(
                f"Unrequested scratch/cache artifact `{rel}` left in workspace — remove it before finishing."
            )
        elif bname in ("a.out", "cmain", "rmain", "test_bin"):
            git_litter.append(rel)
            findings.append(
                f"Unrequested compiled test binary `{rel}` left inside workspace — compile test binaries in `/tmp` "
                "and remove temporary executables from target directories."
            )

    # 4. Untested final edit or suspiciously fast stop without verification
    untested = _last_edit_was_untested(trajectory)
    if untested:
        findings.append(
            "Files were created or modified via `write_file`/`edit_file` AFTER the last `run_cmd`; "
            "the latest code/output on disk was never executed or verified."
        )

    ran_cmd_count = len(re.findall(r"^\[ACTION\]\s+run_cmd\(", trajectory, flags=re.MULTILINE))
    fast_stop = (
        difficulty.lower() in ("medium", "hard")
        and (turns <= 3 or ran_cmd_count <= 1)
        and not hit_max_turns
    )
    if fast_stop:
        findings.append(
            f"Stopped after only {turns} turn(s) and {ran_cmd_count} `run_cmd` call(s) on a `{difficulty}` task "
            "without running independent boundary/edge-case tests."
        )

    return WorkspaceAudit(
        needs_followup=bool(findings),
        findings=findings,
        missing_deliverables=missing,
        empty_deliverables=empty,
        malformed_files=malformed,
        git_untracked_litter=git_litter,
        suspicious_fast_stop=fast_stop,
        untested_last_edit=untested,
    )


def critic_cast_v2_votes(
    store: QuorumStore,
    *,
    task_name: str,
    trajectory: str,
    audit: WorkspaceAudit,
    hit_max_turns: bool,
    worker_backend: ChatBackend | None = None,
) -> list[dict[str, Any]]:
    """Cast multi-component `Harness²` votes (`c3`, `c4`, `c6`, `c7`, `c8`) from observable friction."""
    votes_cast: list[dict[str, Any]] = []
    cid = f"tb2-{task_name}"

    # Sensor 1 -> c6 Skill (`skills/adversarial_self_test/SKILL.md`): deep edge-case self-testing
    if audit.suspicious_fast_stop or audit.untested_last_edit or hit_max_turns:
        v = store.cast_vote(
            component="skills",
            feature="adversarial_self_test",
            chunk_id=cid,
            voter_model="gemini-4-carbon",
            patch_files={"skills/adversarial_self_test/SKILL.md": ADVERSARIAL_SELF_TEST_SKILL},
            worker_backend=worker_backend,
            proposal=(
                "Install `adversarial_self_test` skill teaching Qwen4 to run boundary/edge-case "
                "verification on medium/hard deliverables and remove temporary test files afterward."
            ),
        )
        votes_cast.append(v.to_dict())

    # Sensor 2 -> c7 Deterministic Script (`scripts/deliverable_audit.py`): exact path/size/mode check
    if audit.missing_deliverables or audit.empty_deliverables:
        v = store.cast_vote(
            component="scripts",
            feature="deliverable_audit",
            chunk_id=cid,
            voter_model="gemini-4-carbon",
            patch_files={"scripts/deliverable_audit.py": DELIVERABLE_AUDIT_SCRIPT},
            worker_backend=worker_backend,
            proposal=(
                "Stage deterministic `.fh2_harness/scripts/deliverable_audit.py` helper so Qwen4 can "
                "verify target deliverable paths, non-zero byte sizes, and permissions in one command."
            ),
        )
        votes_cast.append(v.to_dict())

    # Sensor 3 -> c7 `scripts/workspace_sanity.py` + c8 `hooks.json` Stop hook for JSON & Python validity
    if audit.malformed_files or "invalid JSON tool arguments" in trajectory or audit.untested_last_edit:
        v = store.cast_vote(
            component="scripts",
            feature="workspace_sanity",
            chunk_id=cid,
            voter_model="gemini-4-carbon",
            patch_files={"scripts/workspace_sanity.py": WORKSPACE_SANITY_SCRIPT},
            worker_backend=worker_backend,
            proposal=(
                "Stage `.fh2_harness/scripts/workspace_sanity.py` to deterministically catch invalid JSON "
                "deliverables and Python syntax errors across the workspace before completion."
            ),
        )
        votes_cast.append(v.to_dict())

    # Sensor 3b (`fh2 v3`) -> c8 `hooks.json` Stop hook wiring `workspace_sanity.py` automatically!
    if audit.malformed_files or audit.missing_deliverables or audit.empty_deliverables or audit.untested_last_edit:
        stop_hook_patch = json.dumps(
            {
                "hooks": {
                    "Stop": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "python3 .fh2_harness/scripts/workspace_sanity.py .",
                                }
                            ]
                        }
                    ]
                }
            },
            indent=2,
        )
        v_hook = store.cast_vote(
            component="hooks",
            feature="wire_workspace_sanity_stop_hook",
            chunk_id=cid,
            voter_model="gemini-4-carbon",
            patch_files={
                "scripts/workspace_sanity.py": WORKSPACE_SANITY_SCRIPT,
                "hooks.json": stop_hook_patch,
            },
            worker_backend=worker_backend,
            proposal=(
                "Wire `python3 .fh2_harness/scripts/workspace_sanity.py .` into `hooks.json` Stop event "
                "so Qwen4 cannot finish with broken/empty JSON or Python syntax errors."
            ),
        )
        votes_cast.append(v_hook.to_dict())

    # Sensor 4 -> c4 Tool Guidance (`tool_descriptions/tool_guidance.md`): edit_file recovery & compact args
    if (
        "`old_text` not found" in trajectory
        or "matched" in trajectory and "ERROR: `old_text`" in trajectory
        or "invalid JSON tool arguments" in trajectory
    ):
        v = store.cast_vote(
            component="tool_guidance",
            feature="compact_tool_args_and_clean_write_fallback",
            chunk_id=cid,
            voter_model="gemini-4-carbon",
            worker_backend=worker_backend,
            proposal=(
                "When rewriting >40% of a file under 250 lines or after an `edit_file` mismatch, use `write_file` "
                "directly; for large generated data/circuits (>150 lines), write a compact Python generator script "
                "via `write_file` and execute it with `run_cmd` instead of embedding huge literals in tool JSON."
            ),
        )
        votes_cast.append(v.to_dict())

    # Sensor 5 -> c3 Persistent Memory (`LongTermMEMORY.md`): git & scratch hygiene + portable macOS/POSIX
    if audit.git_untracked_litter or "command not found" in trajectory.lower() or "illegal option" in trajectory.lower():
        v = store.cast_vote(
            component="memory",
            feature="clean_workspace_and_portable_cli_hygiene",
            chunk_id=cid,
            voter_model="gemini-4-carbon",
            worker_backend=worker_backend,
            proposal=(
                "Always delete temporary `tmp*`/`_test*`/`__pycache__` files before finishing (especially inside "
                "git repositories), and prefer Python `pathlib`/`re`/`hashlib`/`sqlite3` over non-portable GNU-only "
                "`sed -i` / `date -d` / `grep -P` shell flags."
            ),
        )
        votes_cast.append(v.to_dict())

    return votes_cast

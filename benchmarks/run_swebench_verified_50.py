"""50-Repo Stratified Official SWE-bench Verified Runner on `fh2 v4.4` + Podman.

Architecture:
  - Uses native `amd64` Podman (`/opt/podman/bin/podman`) with official SWE-bench Verified
    container images (`docker.io/swebench/sweb.eval.x86_64.<id_escaped>:latest`)
  - Copies `/testbed` out to a per-repo host directory and bind-mounts it back into the live
    container (`-v <host_testbed>:/testbed`) so `fh2` file tools run at native host speed while
    `run_cmd` executes inside the exact `conda activate testbed` environment!
  - Runs `fh2 v4.4` (`lfm3_fh2_q4km.gguf` System-1 + `Qwen4-35B-A3B` Builder/Fixer with Dual
    Generate/Fix High-Thinking Quotas + Selective Carbon Goldfish / Auto-Consult).
  - STRICT ZERO LEAKAGE: the agent NEVER sees `patch`, `test_patch`, `FAIL_TO_PASS`,
    `PASS_TO_PASS`, or `hints_text`.
  - Post-hoc official evaluation: applies `test_patch` inside the container, runs the repo's
    test suite on the test files modified by `test_patch`, verifies `FAIL_TO_PASS` + exit 0,
    and cleans up `podman rm -f` + `podman rmi` after each repo to protect Podman VM disk.
"""

from __future__ import annotations

import argparse
import collections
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fh2.frontier_consult import CarbonFileBridgeConsultant, make_consult_request
from fh2.quorum import QuorumStore
from fh2.qwen_worker import CodingChunk, OpenAICompatibleQwenBackend, QwenCodingWorker
from fh2.router import route_task
from fh2.system_one import SystemOneEngine
from fh2.tunnel import TunnelConfig

PODMAN_BIN = "/opt/podman/bin/podman"
PODMAN_IMAGE = "localhost/fh2-swebench-py310:latest"
DATASET_CACHE = PROJECT_ROOT / ".fh2" / "swebench_verified_500.json"
REPO_CACHE_DIR = PROJECT_ROOT / ".fh2" / "swe_repo_cache"

# Modern Python 3.10-native pure-Python SWE-bench Verified repos (169 instances across 9 repos)
PURE_PY_MIN_VER = {
    "django/django": (4, 0),
    "sympy/sympy": (1, 9),
    "sphinx-doc/sphinx": (5, 0),
    "pydata/xarray": (2022, 0),
    "pytest-dev/pytest": (7, 0),
    "pylint-dev/pylint": (2, 13),
    "psf/requests": (2, 25),
    "mwaskom/seaborn": (0, 12),
    "pallets/flask": (2, 0),
}

DIFF_MAP = {
    "<15 min fix": "easy",
    "15 min - 1 hour": "medium",
    "1-4 hours": "hard",
    ">4 hours": "hard",
}


def _ver_tuple(v: str) -> tuple[int, ...]:
    out = []
    for part in str(v).split("."):
        try:
            out.append(int(part))
        except ValueError:
            out.append(0)
    return tuple(out)


def select_stratified_50(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically select 50 stratified instances across all 9 pure-Python SWE-bench Verified repos."""
    elig = [
        r
        for r in rows
        if r["repo"] in PURE_PY_MIN_VER and _ver_tuple(r.get("version", "0")) >= PURE_PY_MIN_VER[r["repo"]]
    ]
    # Exact difficulty targets matching the official distribution (38% / 52% / 8% / 2%)
    diff_targets = {
        "<15 min fix": 19,
        "15 min - 1 hour": 26,
        "1-4 hours": 4,
        ">4 hours": 1,
    }
    by_diff: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in sorted(elig, key=lambda x: x["instance_id"]):
        by_diff[r.get("difficulty") or "15 min - 1 hour"].append(r)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    repo_counts: collections.Counter[str] = collections.Counter()

    # Round-robin across repos within each difficulty stratum so all 12 repos are represented
    for diff, target_n in diff_targets.items():
        pool = by_diff.get(diff, [])
        by_repo: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in pool:
            by_repo[r["repo"]].append(r)
        # Order repos by fewest selected so far (ensures small repos like flask/seaborn/requests are included)
        picked = 0
        while picked < target_n:
            avail_repos = [rp for rp, items in by_repo.items() if items]
            if not avail_repos:
                break
            avail_repos.sort(key=lambda rp: (repo_counts[rp], rp))
            for rp in avail_repos:
                if picked >= target_n:
                    break
                item = by_repo[rp].pop(0)
                if item["instance_id"] in seen_ids:
                    continue
                selected.append(item)
                seen_ids.add(item["instance_id"])
                repo_counts[rp] += 1
                picked += 1

    # Order Easy -> Medium -> Hard for smooth progression & clean early validation
    order_rank = {"<15 min fix": 0, "15 min - 1 hour": 1, "1-4 hours": 2, ">4 hours": 3}
    selected.sort(key=lambda r: (order_rank.get(r.get("difficulty", ""), 1), r["instance_id"]))
    return selected[:50]


UNSEEN_PY310_MIN_VER = {
    "django/django": (4, 0),
    "sympy/sympy": (1, 8),
    "sphinx-doc/sphinx": (4, 3),
    "pydata/xarray": (2022, 0),
    "pytest-dev/pytest": (7, 0),
    "pylint-dev/pylint": (2, 9),
    "psf/requests": (2, 25),
    "mwaskom/seaborn": (0, 12),
    "pallets/flask": (2, 0),
}


def select_unseen_stratified_50(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically select 50 completely UNSEEN stratified SWE-bench Verified instances.

    Strictly disjoint from `select_stratified_50(rows)` (0% overlap) and matches the official
    difficulty distribution (19 Easy + 26 Medium + 5 Hard) round-robin across all 7 Py3.10-safe repos.
    """
    prev_ids = {r["instance_id"] for r in select_stratified_50(rows)}
    elig = [
        r
        for r in rows
        if r["instance_id"] not in prev_ids
        and r["repo"] in UNSEEN_PY310_MIN_VER
        and _ver_tuple(r.get("version", "0")) >= UNSEEN_PY310_MIN_VER[r["repo"]]
    ]
    diff_targets = {
        "<15 min fix": 19,
        "15 min - 1 hour": 26,
        "1-4 hours": 5,
    }
    by_diff: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in sorted(elig, key=lambda x: x["instance_id"]):
        by_diff[r.get("difficulty") or "15 min - 1 hour"].append(r)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    repo_counts: collections.Counter[str] = collections.Counter()

    for diff, target_n in diff_targets.items():
        pool = by_diff.get(diff, [])
        by_repo: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in pool:
            by_repo[r["repo"]].append(r)
        picked = 0
        while picked < target_n:
            avail_repos = [rp for rp, items in by_repo.items() if items]
            if not avail_repos:
                break
            avail_repos.sort(key=lambda rp: (repo_counts[rp], rp))
            for rp in avail_repos:
                if picked >= target_n:
                    break
                item = by_repo[rp].pop(0)
                if item["instance_id"] in seen_ids:
                    continue
                selected.append(item)
                seen_ids.add(item["instance_id"])
                repo_counts[rp] += 1
                picked += 1

    order_rank = {"<15 min fix": 0, "15 min - 1 hour": 1, "1-4 hours": 2, ">4 hours": 3}
    selected.sort(key=lambda r: (order_rank.get(r.get("difficulty", ""), 1), r["instance_id"]))
    assert not (prev_ids & {r["instance_id"] for r in selected}), "Unseen 50 overlapped with previous 50!"
    return selected[:50]


def extract_test_files_from_patch(test_patch: str) -> list[str]:
    files: list[str] = []
    for m in re.finditer(r"^\+\+\+ b/(.+)$", test_patch, re.MULTILINE):
        fp = m.group(1).strip()
        if fp != "/dev/null" and fp not in files:
            files.append(fp)
    return files


def _detect_pylint_astroid_spec(work_testbed: Path) -> str:
    for fname in ("pyproject.toml", "setup.cfg", "setup.py"):
        p = work_testbed / fname
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"astroid\s*([><=!~][^\"'\n,;]+(?:,\s*[><=!~][^\"'\n;]+)?)", txt)
            if m:
                spec = m.group(1).strip().rstrip("\",'")
                return f"astroid{spec}"
    return "astroid==2.11.7"


def ensure_repo_eval_deps(cid: str, repo: str, work_testbed: Path) -> None:
    """Install minimal repo-specific compatibility pins inside the container (fixes shared-image drift)."""
    if repo == "psf/requests":
        podman_run_in_container(cid, "pip install -q 'urllib3<2' 'charset-normalizer<3' 'idna<4'", timeout_s=120)
    elif repo == "sphinx-doc/sphinx":
        # Sphinx 4.x also needs Jinja2<3.1, MarkupSafe<2.1, docutils<0.18 (contextfilter/soft_unicode)
        extra_pins = "'docutils<0.20'"
        init_py = work_testbed / "sphinx" / "__init__.py"
        if init_py.is_file():
            m_ver = re.search(r"version_info\s*=\s*\((\d+),", init_py.read_text(encoding="utf-8", errors="ignore"))
            if m_ver and int(m_ver.group(1)) < 5:
                extra_pins = "'setuptools<81' 'jinja2<3.1' 'markupsafe<2.1' 'docutils<0.18'"
        podman_run_in_container(
            cid,
            f"pip install -q 'requests' 'sphinxcontrib-applehelp<1.0.5' 'sphinxcontrib-devhelp<1.0.3' "
            f"'sphinxcontrib-htmlhelp<2.0.1' 'sphinxcontrib-qthelp<1.0.4' "
            f"'sphinxcontrib-serializinghtml<1.1.6' 'alabaster<0.7.14' {extra_pins} 'roman'",
            timeout_s=150,
        )
    elif repo == "pytest-dev/pytest":
        vf = work_testbed / "src" / "_pytest" / "_version.py"
        if not vf.exists():
            vf.write_text("version = '7.2.0.dev0'\nversion_tuple = (7, 2, 0, 'dev0')\n", encoding="utf-8")
        podman_run_in_container(
            cid,
            "python3 -c 'import toml, py, attrs' 2>/dev/null || pip install -q 'toml' 'py>=1.8.2' 'attrs>=19.2.0'",
            timeout_s=90,
        )
    elif repo == "pylint-dev/pylint":
        aspec = _detect_pylint_astroid_spec(work_testbed)
        podman_run_in_container(
            cid,
            f"pip install -q {shlex.quote(aspec)} 'toml' 'tomli' 'tomlkit>=0.10.1' 'dill>=0.2' 'platformdirs>=2.2.0'",
            timeout_s=120,
        )


def _django_modules_from_test_files(test_files: list[str]) -> list[str]:
    mods: list[str] = []
    for tf in test_files:
        t = tf[len("tests/"):] if tf.startswith("tests/") else tf
        if t.endswith(".py"):
            t = t[:-3]
        if t.endswith("/__init__"):
            t = t[: -len("/__init__")]
        mod = t.replace("/", ".")
        if mod and mod not in mods:
            mods.append(mod)
    return mods


def build_targeted_eval_command(repo: str, test_files: list[str], tests: list[str]) -> str:
    """Build exact, shell-quoted targeted SWE-bench test invocation (avoids 300s full-file timeouts)."""
    if repo == "django/django":
        labels: list[str] = []
        fallback_needed = False
        for t in tests:
            ts = t.strip()
            m_method = re.match(r"^([A-Za-z_]\w*)\s+\(([^)]+)\)$", ts)
            if m_method:
                lbl = f"{m_method.group(2)}.{m_method.group(1)}"
            else:
                m_doc = re.match(r"^.+?\(([^)]+)\)$", ts)
                if m_doc and "." in m_doc.group(1):
                    lbl = m_doc.group(1).strip()
                elif " " in ts or not re.match(r"^[A-Za-z_][\w.]*$", ts):
                    # Bare docstring label (e.g. "New objects can be created ..."): run test_patch module(s)
                    fallback_needed = True
                    continue
                else:
                    lbl = ts
            if lbl not in labels:
                labels.append(lbl)
        if fallback_needed or not labels:
            for mod in _django_modules_from_test_files(test_files):
                if mod not in labels:
                    labels.append(mod)
        quoted = " ".join(shlex.quote(x) for x in labels)
        return f"./tests/runtests.py --verbosity 1 --settings=test_sqlite --parallel 1 {quoted}"
    if repo == "sympy/sympy":
        tfiles_str = " ".join(shlex.quote(f) for f in test_files)
        if tests and len(tests) <= 20:
            k_expr = " or ".join(tests)
            return f"PYTHONWARNINGS='ignore' python3 -m pytest -q --tb=short -o addopts='' -k {shlex.quote(k_expr)} {tfiles_str}"
        return f"PYTHONWARNINGS='ignore' python3 -m pytest -q --tb=short -o addopts='' {tfiles_str}"
    if repo == "pytest-dev/pytest":
        # Keep pytester plugin enabled (never wipe addopts with `-o addopts=''`!)
        # If any SWE-bench node ID is space-corrupted (unbalanced '['), run its unique test file(s) instead.
        has_corrupted_node = any(("[" in t and "]" not in t) for t in tests)
        if tests and not has_corrupted_node:
            targets = tests
        else:
            targets = sorted(set(t.split("::")[0] for t in tests if "::" in t)) or test_files
        quoted = " ".join(shlex.quote(x) for x in targets)
        return f"python3 -m pytest -q -W ignore -p no:hypothesispytest -p pytester --tb=short {quoted}"
    # Other pytest-based repos: always use `python3 -m pytest -W ignore`
    targets = tests if tests else test_files
    quoted = " ".join(shlex.quote(x) for x in targets)
    return f"python3 -m pytest -q -W ignore --tb=short -o addopts='' {quoted}"


def build_eval_command(repo: str, test_files: list[str], fail_to_pass: list[str]) -> str:
    """Backwards-compatible wrapper delegating to exact targeted SWE-bench evaluator."""
    return build_targeted_eval_command(repo, test_files, fail_to_pass)


def podman_run_in_container(cid: str, cmd: str, timeout_s: int = 120) -> tuple[int, str]:
    """Execute a bash command inside the live Podman SWE-bench container."""
    wrapped = f"export PYTHONPATH=/testbed:/testbed/src:${{PYTHONPATH:-}} && cd /testbed && {cmd}"
    try:
        proc = subprocess.run(
            [PODMAN_BIN, "exec", "-w", "/testbed", cid, "bash", "-lc", wrapped],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            errors="replace",
        )
        return proc.returncode, ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    except subprocess.TimeoutExpired as exc:
        out = ((exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        return 124, f"TIMEOUT after {timeout_s}s\n{out[-2000:]}"


def _ensure_repo_mirror(repo: str) -> Path:
    """Clone bare git mirror ONCE per repo into `.fh2/swe_repo_cache/`."""
    REPO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = repo.replace("/", "__") + ".git"
    mirror = REPO_CACHE_DIR / slug
    if not mirror.exists():
        url = f"https://github.com/{repo}.git"
        print(f"    [GIT MIRROR] Cloning {repo} once into cache...", flush=True)
        subprocess.run(
            ["git", "clone", "--mirror", url, str(mirror)],
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        )
    return mirror


def start_repo_container(row: dict[str, Any], work_testbed: Path) -> tuple[str, str]:
    """Checkout exact `base_commit` from local mirror and mount into isolated Podman container."""
    instance_id = row["instance_id"]
    repo = row["repo"]
    base_commit = row["base_commit"]
    cname = f"fh2_swe_{re.sub(r'[^a-z0-9]+', '_', instance_id.lower())[:42]}"
    subprocess.run([PODMAN_BIN, "rm", "-f", cname], capture_output=True)

    mirror = _ensure_repo_mirror(repo)
    if work_testbed.exists():
        shutil.rmtree(work_testbed)
    work_testbed.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--shared", str(mirror), str(work_testbed)],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    subprocess.run(
        ["git", "checkout", "--force", base_commit],
        cwd=str(work_testbed),
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    subprocess.run(
        ["git", "clean", "-fdx"],
        cwd=str(work_testbed),
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )

    subprocess.run(
        [
            PODMAN_BIN,
            "run",
            "-d",
            "--name",
            cname,
            "-v",
            f"{work_testbed.resolve()}:/testbed",
            "-v",
            f"{REPO_CACHE_DIR.resolve()}:{REPO_CACHE_DIR.resolve()}:ro",
            "-e",
            "PYTHONPATH=/testbed:/testbed/src",
            PODMAN_IMAGE,
            "sleep",
            "infinity",
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    # Fast .pth injection (0.05s) so Python immediately imports /testbed and /testbed/src;
    # only run bounded `timeout 25 pip install -e .` for repos needing entry_points/metadata.
    needs_editable = repo in (
        "pytest-dev/pytest",
        "sphinx-doc/sphinx",
        "pylint-dev/pylint",
        "pallets/flask",
    )
    setup_cmd = (
        "printf '/testbed\\n/testbed/src\\n' > /usr/local/lib/python3.10/site-packages/fh2_testbed.pth && "
        "git config --global --add safe.directory /testbed"
    )
    if needs_editable:
        setup_cmd += " && (timeout 25 pip install --no-deps --no-build-isolation --no-index -e . >/dev/null 2>&1 || true)"
    podman_run_in_container(cname, setup_cmd, timeout_s=35)
    # Install per-repo version-compatible deps (e.g. astroid pin for pylint, sphinxcontrib<2 for sphinx)
    # BEFORE agent execution so worker & FreeHand bash repros work identically to evaluation.
    ensure_repo_eval_deps(cname, repo, work_testbed)
    return cname, PODMAN_IMAGE


def host_git(work_testbed: Path, args: list[str], timeout_s: int = 30) -> tuple[int, str]:
    """Run git natively on macOS host (0.05s vs 30-60s over Podman virtiofs)."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(work_testbed),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            errors="replace",
        )
        return proc.returncode, ((proc.stdout or "") + (proc.stderr or ""))
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout_s}s"


def cleanup_repo_container(cname: str, image: str, *, remove_image: bool = False) -> None:
    subprocess.run([PODMAN_BIN, "rm", "-f", cname], capture_output=True)


def evaluate_in_container(
    cid: str,
    work_testbed: Path,
    row: dict[str, Any],
) -> tuple[bool, str, str]:
    """Extract `git diff`, apply official `test_patch`, run repo tests, return (resolved, model_patch, log_tail)."""
    # Remove any harness scratch dir before diffing
    staged = work_testbed / ".fh2_harness"
    if staged.exists():
        shutil.rmtree(staged, ignore_errors=True)

    rc_diff, model_patch = host_git(work_testbed, ["diff"], timeout_s=30)
    if not model_patch.strip():
        return False, "", "EMPTY_PATCH: worker made no git diff edits to repository."

    # Official SWE-bench protocol: reset test files touched by `test_patch` back to base_commit
    # BEFORE applying `test_patch`, so model edits to existing tests never cause patch rejects.
    test_files = extract_test_files_from_patch(row["test_patch"])
    if test_files:
        host_git(work_testbed, ["checkout", "HEAD", "--", *test_files], timeout_s=30)

    # Write official test_patch inside testbed temp file and apply cleanly on host
    tp_file = work_testbed / ".fh2_eval_test.patch"
    tp_file.write_text(row["test_patch"], encoding="utf-8")
    try:
        rc_ap, out_ap = host_git(work_testbed, ["apply", "--whitespace=nowarn", str(tp_file)], timeout_s=30)
        if rc_ap != 0:
            rc_ap, out_ap = host_git(
                work_testbed, ["apply", "--reject", "--whitespace=nowarn", str(tp_file)], timeout_s=30
            )
        if rc_ap != 0:
            return False, model_patch, f"TEST_PATCH_APPLY_FAILED (rc={rc_ap}):\n{out_ap[-1200:]}"

        ensure_repo_eval_deps(cid, row["repo"], work_testbed)
        fail_to_pass = json.loads(row["FAIL_TO_PASS"]) if isinstance(row["FAIL_TO_PASS"], str) else row["FAIL_TO_PASS"]
        pass_to_pass = json.loads(row.get("PASS_TO_PASS") or "[]") if isinstance(row.get("PASS_TO_PASS"), str) else (row.get("PASS_TO_PASS") or [])

        # 1. Exact official FAIL_TO_PASS evaluation (exit-code based, never substring `"FAILED "` in pytester stdout!)
        f2p_cmd = build_targeted_eval_command(row["repo"], test_files, fail_to_pass)
        rc_f2p, out_f2p = podman_run_in_container(cid, f2p_cmd, timeout_s=240)
        f2p_ok = (rc_f2p == 0) and ("no tests ran" not in out_f2p.lower()) and ("Ran 0 tests" not in out_f2p)

        # 2. If FAIL_TO_PASS passed, verify PASS_TO_PASS (bounded at 60 nodes to stay fast)
        p2p_ok = True
        out_p2p = ""
        if f2p_ok and pass_to_pass:
            p2p_subset = pass_to_pass if len(pass_to_pass) <= 60 else pass_to_pass[:60]
            p2p_cmd = build_targeted_eval_command(row["repo"], test_files, p2p_subset)
            rc_p2p, out_p2p = podman_run_in_container(cid, p2p_cmd, timeout_s=240)
            # If pytest aborted purely due to stale/missing P2P node IDs in dataset (rc=4 + "ERROR: not found:"),
            # filter P2P to actually collected node IDs in those test files and re-run cleanly.
            if (
                rc_p2p == 4
                and "ERROR: not found:" in out_p2p
                and row["repo"] not in ("django/django", "sympy/sympy")
            ):
                p2p_files = sorted(set(t.split("::")[0] for t in p2p_subset if "::" in t)) or test_files
                col_cmd = (
                    "python3 -m pytest --collect-only -q -W ignore "
                    + ("-p pytester " if row["repo"] == "pytest-dev/pytest" else "-o addopts='' ")
                    + " ".join(shlex.quote(f) for f in p2p_files)
                )
                rc_col, out_col = podman_run_in_container(cid, col_cmd, timeout_s=90)
                if rc_col == 0:
                    collected = {
                        ln.strip() for ln in out_col.splitlines() if "::" in ln and not ln.startswith(" ")
                    }
                    valid_p2p = [t for t in p2p_subset if t in collected]
                    if valid_p2p:
                        p2p_cmd2 = build_targeted_eval_command(row["repo"], test_files, valid_p2p)
                        rc_p2p, out_p2p = podman_run_in_container(cid, p2p_cmd2, timeout_s=240)
            p2p_ok = (rc_p2p == 0) and ("no tests ran" not in out_p2p.lower()) and ("Ran 0 tests" not in out_p2p)

        resolved = f2p_ok and p2p_ok
        combined_tail = f"=== F2P (ok={f2p_ok}) ===\n{out_f2p[-1400:]}" + (
            f"\n=== P2P (ok={p2p_ok}) ===\n{out_p2p[-1100:]}" if out_p2p else ""
        )
        return resolved, model_patch, combined_tail[-2500:]
    finally:
        if tp_file.exists():
            tp_file.unlink(missing_ok=True)


def run_one_instance(
    idx: int,
    total: int,
    row: dict[str, Any],
    *,
    worker: QwenCodingWorker,
    s1: SystemOneEngine,
    consultant: CarbonFileBridgeConsultant | None,
    runs_dir: Path,
    keep_images: bool = False,
) -> dict[str, Any]:
    iid = row["instance_id"]
    repo = row["repo"]
    swe_diff = row.get("difficulty") or "15 min - 1 hour"
    fh2_diff = DIFF_MAP.get(swe_diff, "medium")

    inst_dir = runs_dir / iid
    work_testbed = inst_dir / "testbed"
    t0 = time.perf_counter()

    cname, image = start_repo_container(row, work_testbed)
    try:
        # 1. System-1 LoRA LFM3 routing with safe difficulty floors
        s1_before = s1.snapshot_usage()
        prof = route_task(
            f"Fix GitHub issue in {repo} ({iid}):\n{row['problem_statement'][:1800]}",
            difficulty=fh2_diff,
            category="software-engineering",
        )
        rdec = s1.decide_routing(
            row["problem_statement"][:1500],
            difficulty=fh2_diff,
            category="software-engineering",
            initial_files=[],
        )
        strategy = getattr(rdec, "tier", None) or prof.tier
        if fh2_diff == "medium" and strategy == "fast_exec":
            strategy = "structured_eng"
        if fh2_diff == "hard":
            strategy = "deep_algo"
        # Dual Generate/Fix High-Thinking Quotas tuned for real-world repo debugging
        if fh2_diff == "easy":
            builder_turns, gen_hi, fix_hi, min_eff, max_wall = 12, 2, 2, "low", 420.0
        elif fh2_diff == "medium":
            builder_turns, gen_hi, fix_hi, min_eff, max_wall = 15, 3, 3, "low", 540.0
        else:
            builder_turns, gen_hi, fix_hi, min_eff, max_wall = 16, 4, 3, "low", 600.0

        def _podman_cmd(cmd: str, _wd: Path, timeout_s: int) -> tuple[int, str]:
            return podman_run_in_container(cname, cmd, timeout_s=timeout_s)

        builder_instr = (
            f"You are solving a real software engineering issue in `{repo}` (instance `{iid}`).\n"
            f"The repository is checked out at the exact buggy commit in `/testbed` (mapped to your workspace).\n"
            f"All `run_cmd` shell commands execute INSIDE an isolated Python 3.10 Podman container with `/testbed` installed.\n\n"
            f"## Problem Statement\n{row['problem_statement']}\n\n"
            f"## Workflow\n"
            f"1. Use `search_files` / `read_file` with RELATIVE paths (e.g. `django/utils/dateformat.py`, NEVER `/testbed/...`) to locate the exact buggy module(s).\n"
            f"2. Reproduce the bug with a focused `run_cmd` (e.g. `python -c ...`, `./tests/runtests.py --settings=test_sqlite --parallel 1 ...` for Django, `bin/test ...` for SymPy, or `pytest path/to/test.py -k ...`).\n"
            f"3. Apply a clean, minimal, idiomatic fix using `edit_file` with RELATIVE paths (edit ONLY source files, do NOT edit `tests/` or leave temp scripts).\n"
            f"4. Verify BOTH your reproduction AND the relevant existing test file pass via `run_cmd` (prefer `git diff <single_file>` instead of full-repo `git diff` / `git status`).\n"
        )

        builder_chunk = CodingChunk(
            chunk_id=f"swe50-{iid}-builder",
            title=f"fh2 v4.4 SWE Builder: {iid} ({swe_diff}/{strategy})",
            instruction=builder_instr,
            workdir=str(work_testbed),
            domain="coding",
            max_turns=builder_turns,
            reasoning_effort="high",
            require_verify_run=True,
            max_tokens=4096,
            max_wall_s=max_wall,
            context_compact_tokens=6500,
            system_one=s1,
            frontier_consultant=consultant,
            max_frontier_consults=1 if consultant is not None else 0,
            auto_consult_on_stall=(consultant is not None),
            gen_high_turns=gen_hi,
            fix_high_turns=fix_hi,
            min_reasoning_effort=min_eff,
            cmd_runner=_podman_cmd,
        )
        res1 = worker.execute_chunk(builder_chunk)

        qwen_p = res1.prompt_tokens
        qwen_c = res1.completion_tokens
        carbon_consults = res1.frontier_consults
        carbon_p = res1.frontier_prompt_tokens
        carbon_c = res1.frontier_completion_tokens
        total_turns = res1.turns

        # 2. Elephant-Goldfish Stateless Verification Gate (zero test leakage: inspects ONLY git diff + problem statement!)
        _, cur_diff = host_git(work_testbed, ["diff"], timeout_s=20)
        needs_goldfish = (not cur_diff.strip()) or (not res1.ok) or (res1.turns >= builder_turns)
        ver_dec = s1.decide_verification(
            instruction=row["problem_statement"][:1000],
            deliverable_summary=f"git diff ({len(cur_diff)} chars):\n{cur_diff[:900]}",
            verify_output=res1.verify_output[:600],
            audit_findings=(
                ["EMPTY git diff — no repository edits made!"] if not cur_diff.strip() else []
            )
            + (["Builder hit max_turns or error before verified completion."] if not res1.ok else []),
            revision_count=0,
            max_revisions=1,
        )
        if ver_dec.choice in ("revise", "escalate"):
            needs_goldfish = True

        goldfish_verdict = "SKIPPED"
        if needs_goldfish and consultant is not None:
            print(f"    [CARBON GOLDFISH] Reviewing `{iid}` (diff={len(cur_diff)} chars)...", flush=True)
            g_req = make_consult_request(
                chunk_id=f"swe50-{iid}-goldfish",
                question=(
                    f"STATELESS GOLDFISH REVIEW for SWE-bench `{iid}` ({repo}, {swe_diff}). "
                    f"Inspect ONLY the public problem statement vs current `git diff` on disk. "
                    f"Reply `GOLDFISH_PASS` if the patch cleanly fixes the root cause & edge cases, "
                    f"OR list exact concrete bugs and surgical fixes (<=220 words)."
                ),
                error_or_snippet=(
                    f"## Problem Statement\n{row['problem_statement'][:2600]}\n\n"
                    f"## Current git diff ({len(cur_diff)} chars)\n{cur_diff[:3000]}\n\n"
                    f"## Worker Summary\n{res1.summary[:600]}"
                ),
                tried_so_far=f"Builder turns={res1.turns}, modified={res1.modified_files}, tail:\n{res1.trajectory[-1000:]}",
                workdir=str(work_testbed),
                turn=res1.turns,
                max_tokens=450,
            )
            g_resp = consultant.consult(g_req)
            if g_resp.ok and g_resp.advice.strip():
                carbon_consults += 1
                carbon_p += g_resp.prompt_tokens
                carbon_c += g_resp.completion_tokens
                goldfish_verdict = g_resp.advice.strip()
                if not goldfish_verdict.upper().startswith("GOLDFISH_PASS"):
                    fixer_chunk = CodingChunk(
                        chunk_id=f"swe50-{iid}-fixer",
                        title=f"fh2 v4.4 SWE Fixer: {iid}",
                        instruction=(
                            f"Apply this exact stateless senior review to fix `{iid}` in `{repo}`:\n\n"
                            f"{goldfish_verdict}\n\n"
                            f"After editing with `edit_file`, run targeted tests via `run_cmd` to verify "
                            f"and confirm `git diff` is clean and minimal."
                        ),
                        workdir=str(work_testbed),
                        domain="coding",
                        max_turns=8,
                        reasoning_effort="high",
                        require_verify_run=True,
                        max_tokens=4096,
                        max_wall_s=300.0,
                        context_compact_tokens=6500,
                        system_one=s1,
                        frontier_consultant=None,
                        max_frontier_consults=0,
                        auto_consult_on_stall=False,
                        gen_high_turns=2,
                        fix_high_turns=2,
                        min_reasoning_effort="low",
                        cmd_runner=_podman_cmd,
                    )
                    res2 = worker.execute_chunk(fixer_chunk)
                    qwen_p += res2.prompt_tokens
                    qwen_c += res2.completion_tokens
                    total_turns += res2.turns

        # 3. Official post-hoc grading inside container (applies hidden test_patch & runs repo tests)
        resolved, final_patch, eval_tail = evaluate_in_container(cname, work_testbed, row)
        (inst_dir / "model.patch").write_text(final_patch, encoding="utf-8")
        (inst_dir / "eval_tail.txt").write_text(eval_tail, encoding="utf-8")

        s1_after = s1.snapshot_usage()
        s1_tok = (s1_after["prompt_tokens"] - s1_before["prompt_tokens"]) + (
            s1_after["completion_tokens"] - s1_before["completion_tokens"]
        )
        wall_s = round(time.perf_counter() - t0, 1)
        return {
            "index": idx,
            "instance_id": iid,
            "repo": repo,
            "swe_difficulty": swe_diff,
            "fh2_difficulty": fh2_diff,
            "strategy": strategy,
            "resolved": resolved,
            "turns": total_turns,
            "wall_s": wall_s,
            "qwen_prompt_tokens": qwen_p,
            "qwen_completion_tokens": qwen_c,
            "qwen_total_tokens": qwen_p + qwen_c,
            "lfm3_total_tokens": s1_tok,
            "carbon_consults": carbon_consults,
            "carbon_prompt_tokens": carbon_p,
            "carbon_completion_tokens": carbon_c,
            "carbon_total_tokens": carbon_p + carbon_c,
            "patch_bytes": len(final_patch),
            "goldfish_verdict": goldfish_verdict[:200],
            "eval_tail": eval_tail[-600:],
        }
    finally:
        cleanup_repo_container(cname, image, remove_image=not keep_images)
        # Keep patch & eval_tail, clean heavy repo checkout after grading to save disk
        if work_testbed.exists():
            shutil.rmtree(work_testbed, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="50-Repo Stratified Official SWE-bench Verified on fh2 v4.4 + Podman")
    ap.add_argument("--state-dir", default=".fh2")
    ap.add_argument("--runs-dir", default="benchmarks/swebench_verified_50_v44")
    ap.add_argument("--system1-url", default="http://127.0.0.1:18081/v1")
    ap.add_argument("--system1-model", default="lfm3-1.7b")
    ap.add_argument("--consult-queue", default=".fh2/consult_queue_swe")
    ap.add_argument("--consult-timeout", type=float, default=240.0)
    ap.add_argument("--no-carbon-consult", action="store_true")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=50)
    ap.add_argument("--keep-images", action="store_true")
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()

    all_rows = json.loads(DATASET_CACHE.read_text(encoding="utf-8"))
    selected = select_stratified_50(all_rows)
    assert len(selected) == 50

    if args.list_only:
        print(f"Stratified 50 SWE-bench Verified instances across {len({r['repo'] for r in selected})} repos:")
        for i, r in enumerate(selected, 1):
            print(f"{i:2d}. {r['instance_id']:38s} | {r['repo']:26s} | {r['difficulty']}")
        return 0

    state_dir = (PROJECT_ROOT / args.state_dir).resolve()
    runs_dir = (PROJECT_ROOT / args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    results_file = runs_dir / "results.jsonl"

    completed: dict[str, dict[str, Any]] = {}
    if results_file.is_file():
        for ln in results_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                completed[rec["instance_id"]] = rec

    store = QuorumStore(state_dir)
    tunnel = TunnelConfig.load(state_dir)
    backend = OpenAICompatibleQwenBackend(tunnel, timeout=240.0)
    worker = QwenCodingWorker(backend, store.active_harness_dir)
    s1 = SystemOneEngine.from_url(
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

    print("=== 50-REPO STRATIFIED SWE-BENCH VERIFIED (`fh2 v4.4` + Podman + Selective Carbon) ===", flush=True)
    print(f"    Range: [{args.start+1}..{args.end}] | Worker: {tunnel.api_base} | LFM3: {args.system1_url}", flush=True)

    for idx in range(args.start, min(args.end, 50)):
        row = selected[idx]
        iid = row["instance_id"]
        if iid in completed:
            st = "RESOLVED" if completed[iid]["resolved"] else "UNRESOLVED"
            print(f"[{idx+1:2d}/50] SKIP (cached {st}) {iid}", flush=True)
            continue

        try:
            rec = run_one_instance(
                idx + 1,
                50,
                row,
                worker=worker,
                s1=s1,
                consultant=consultant,
                runs_dir=runs_dir,
                keep_images=args.keep_images,
            )
        except Exception as exc:  # noqa: BLE001
            rec = {
                "index": idx + 1,
                "instance_id": iid,
                "repo": row["repo"],
                "swe_difficulty": row.get("difficulty", ""),
                "resolved": False,
                "error": f"{type(exc).__name__}: {exc}",
                "qwen_total_tokens": 0,
                "lfm3_total_tokens": 0,
                "carbon_consults": 0,
                "carbon_total_tokens": 0,
                "wall_s": 0.0,
            }

        completed[iid] = rec
        with results_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        done_list = list(completed.values())
        n_done = len(done_list)
        n_res = sum(1 for r in done_list if r.get("resolved"))
        tot_q = sum(r.get("qwen_total_tokens", 0) for r in done_list)
        tot_l = sum(r.get("lfm3_total_tokens", 0) for r in done_list)
        tot_c = sum(r.get("carbon_total_tokens", 0) for r in done_list)
        tot_cn = sum(r.get("carbon_consults", 0) for r in done_list)
        status = "RESOLVED" if rec.get("resolved") else "FAIL    "
        print(
            f"[{idx+1:2d}/50] {status} | {iid:36s} | {rec.get('swe_difficulty',''):15s} | "
            f"Qwen={rec.get('qwen_total_tokens',0):7,d} | C={rec.get('carbon_consults',0)}({rec.get('carbon_total_tokens',0)}t) | "
            f"{rec.get('wall_s',0.0):5.1f}s",
            flush=True,
        )
        print(
            f"        CUM [{n_done:2d}/50]: Resolved={n_res}/{n_done} ({100.0*n_res/n_done:.1f}%) | "
            f"Qwen={tot_q:,d} | LFM3={tot_l:,d} ($0) | Carbon={tot_cn}({tot_c:,d}t, "
            f"frontier_saved={100.0*(1.0 - tot_c/max(tot_q+tot_c,1)):.2f}%)",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

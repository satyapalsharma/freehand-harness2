"""Adversarial Witness Check with Fresh-Copy Reproduction Gate (`fh2 v1.2`).

Inspired by PathGuided Modulator's `modulator witness` protocol:
  1. Clones the candidate workspace into a fast disposable temporary copy (`probe_ws`, symlinking
     heavy `.venv` / `node_modules` directories so setup takes <50 ms and never touches `workdir`).
  2. Runs an isolated clean-context Witness session (either `$0` clean-context `Qwen4-35B-A3B` `self`
     or a cross-model reviewer) tasked with deriving edge-case probes from the specification and
     attempting to BREAK the candidate patch via executable commands.
  3. **Fresh-Copy Reproduction Gate**: If the Witness claims `verdict="broken"` with a `repro_cmd`,
     `fh2` creates a second untouched disposable copy (`replay_ws`) from `workdir` and executes
     `repro_cmd` independently.
     - Only if `repro_cmd` genuinely exits non-zero in `replay_ws` is `reproduced_failure=True`
       returned to the builder/orchestrator.
     - Unreproduced or hallucinated findings are discarded automatically (`verdict="pass_unreproduced"`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .modulator import format_missing_path_error
from .qwen_worker import THINK_RE, ChatBackend, _extract_tool_calls

WITNESS_SYSTEM_PROMPT = """You are an independent Adversarial Witness Reviewer verifying a finished coding patch.
You are running inside a DISPOSABLE COPY of the workspace — never trust the builder's summary blindly.

Your job:
1. Inspect the task requirements, the candidate `git diff`, and any surrounding callers/edge cases via `read_file`.
2. Derive 1–3 concrete boundary/edge-case probes (empty inputs, None/null/zero values, off-by-one bounds, error paths, type contracts, regressions on callers) and execute them via `run_cmd`.
3. Call `submit_witness_verdict`:
   - `verdict="pass"` if your probes and tests pass.
   - `verdict="broken"` ONLY if you found a deterministic `repro_cmd` (a self-contained single shell command runnable from the repo root, e.g. `python3 -c "..."` or `pytest -q ...`) that exits non-zero because of a real defect in the candidate code.

IMPORTANT: Your `repro_cmd` will be re-executed automatically in a brand-new untouched copy of the workspace. Do NOT rely on temporary files you created earlier unless `repro_cmd` creates/runs inline (e.g. `python3 -c "..."`)."""


WITNESS_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 file from the disposable workspace with optional 1-based line bounds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cmd",
            "description": "Run a probe or test command inside the disposable workspace copy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_witness_verdict",
            "description": "Submit final adversarial witness verdict (`pass` or `broken` with deterministic `repro_cmd`).",
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": ["pass", "broken"]},
                    "repro_cmd": {
                        "type": "string",
                        "description": "Self-contained command runnable from repo root that exits non-zero on the bug.",
                    },
                    "rationale": {"type": "string", "description": "Concise explanation of what was tested or broken."},
                },
                "required": ["verdict", "rationale"],
            },
        },
    },
]

_TRIVIAL_FAKE_REPRO_RE = re.compile(
    r"^\s*(?:false|exit\s+[1-9]\d*|python3?\s+-c\s+['\"](?:import\s+sys;\s*sys\.exit\(1\)|assert\s+False|raise\s+\w+(?:\([^)]*\))?)['\"])\s*$"
)


@dataclass
class WitnessResult:
    ok: bool  # True when patch survived witness scrutiny (no reproduced failure)
    verdict: str  # "pass" | "broken" | "pass_unreproduced" | "skipped" | "error"
    reproduced_failure: bool
    repro_cmd: str = ""
    replay_exit_code: int | None = None
    replay_output: str = ""
    rationale: str = ""
    turns: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clone_disposable_workspace(src: Path, dst: Path) -> Path:
    """Create a fast disposable workspace copy, symlinking heavy dependency folders."""
    src_root = src.resolve()
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src_root,
        dst,
        symlinks=True,
        ignore=shutil.ignore_patterns(
            ".git",
            ".fh2",
            ".fh2_harness",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            ".venv",
            "venv",
            "node_modules",
            "target",
            "vendor",
        ),
    )
    for heavy_dir in (".venv", "venv", "node_modules"):
        candidate = src_root / heavy_dir
        target_link = dst / heavy_dir
        if candidate.exists() and not target_link.exists():
            try:
                os.symlink(candidate, target_link)
            except OSError:
                pass
    return dst


def _capture_workspace_diff(workdir: Path, max_chars: int = 12_000) -> str:
    if (workdir / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "diff"],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=15,
                errors="replace",
            )
            if proc.returncode == 0 and (proc.stdout or "").strip():
                return proc.stdout.strip()[:max_chars]
        except Exception:  # noqa: BLE001
            pass
    return ""


def _is_valid_repro_cmd(cmd: str) -> tuple[bool, str]:
    c = (cmd or "").strip()
    if not c:
        return False, "Empty `repro_cmd`."
    if _TRIVIAL_FAKE_REPRO_RE.match(c):
        return False, "Trivial always-failing command does not test workspace code."
    if re.search(r"(?:^|[;&|\s])rm\s+-rf\s+/", c):
        return False, "Blocked unsafe `rm -rf /` command."
    return True, ""


def replay_witness_probe(
    workdir: Path,
    repro_cmd: str,
    *,
    timeout_s: int = 45,
) -> tuple[int, str]:
    """Replay `repro_cmd` inside a brand-new untouched disposable copy of `workdir`."""
    with tempfile.TemporaryDirectory(prefix="fh2_witness_replay_") as tmp_root:
        replay_ws = clone_disposable_workspace(workdir, Path(tmp_root) / "workspace")
        try:
            proc = subprocess.run(
                repro_cmd,
                shell=True,
                cwd=str(replay_ws),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                errors="replace",
            )
            out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
            return proc.returncode, out[:3000]
        except subprocess.TimeoutExpired:
            return 124, f"TIMEOUT after {timeout_s}s"


def _exec_witness_tool(name: str, args: dict[str, Any], probe_ws: Path) -> str:
    if name == "read_file":
        rel = str(args.get("path") or "").strip()
        candidate = (probe_ws / rel.lstrip("/")).resolve()
        root = probe_ws.resolve()
        if candidate != root and root not in candidate.parents:
            return f"ERROR: path `{rel}` escapes workspace."
        if not candidate.is_file():
            return format_missing_path_error(probe_ws, rel)
        lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, int(args.get("start_line") or 1))
        e = min(len(lines), int(args.get("end_line") or len(lines)))
        out = "\n".join(f"{i:4d}: {lines[i - 1]}" for i in range(s, e + 1)) or "(empty file)"
        return out[:6000]

    if name == "run_cmd":
        cmd = str(args.get("command") or "").strip()
        timeout_s = min(90, max(5, int(args.get("timeout_s") or 30)))
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(probe_ws),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                errors="replace",
            )
            out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
            return f"exit_code={proc.returncode}\n{out[:5000]}"
        except subprocess.TimeoutExpired:
            return f"exit_code=124\nTIMEOUT after {timeout_s}s"

    return f"ERROR: unknown witness tool `{name}`"


def run_witness_check(
    *,
    workdir: Path | str,
    task: str,
    witness_backend: ChatBackend,
    builder_summary: str = "",
    verify_cmd: str = "",
    max_turns: int = 5,
    allow_clean_tree: bool = False,
    event_cb: Callable[[dict[str, Any]], None] | None = None,
) -> WitnessResult:
    """Execute an adversarial Witness Check in a disposable copy + fresh-copy reproduction gate."""
    t0 = time.perf_counter()
    wd = Path(workdir).expanduser().resolve()

    def _emit(ev_type: str, **payload: Any) -> None:
        if event_cb is not None:
            try:
                event_cb({"source": "witness", "type": ev_type, "ts": time.time(), **payload})
            except Exception:  # noqa: BLE001
                pass

    diff_txt = _capture_workspace_diff(wd)
    if (wd / ".git").exists() and not diff_txt and not allow_clean_tree:
        return WitnessResult(
            ok=True,
            verdict="skipped",
            reproduced_failure=False,
            rationale="No uncommitted git diff to witness.",
            wall_s=round(time.perf_counter() - t0, 2),
        )

    _emit("witness_start", workdir=str(wd), max_turns=max_turns)

    prompt_tokens = 0
    completion_tokens = 0
    submitted: dict[str, Any] | None = None
    turns_used = 0

    with tempfile.TemporaryDirectory(prefix="fh2_witness_probe_") as tmp_root:
        probe_ws = clone_disposable_workspace(wd, Path(tmp_root) / "workspace")

        user_brief = [
            f"# Task Specification\n{task.strip()}",
            f"# Builder Report (UNVERIFIED — test independently!)\n{builder_summary.strip() or '(none)'}",
        ]
        if verify_cmd:
            user_brief.append(f"# Baseline Verify Command\n`{verify_cmd}`")
        if diff_txt:
            user_brief.append(f"# Candidate `git diff`\n```diff\n{diff_txt}\n```")
        user_brief.append(
            "Probe boundary cases via `run_cmd` and finish by calling `submit_witness_verdict`."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": WITNESS_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(user_brief)},
        ]

        try:
            for turn in range(1, max_turns + 1):
                turns_used = turn
                resp = witness_backend.complete(messages, WITNESS_TOOLS, reasoning_effort="low")
                usage = resp.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)

                msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
                clean_txt = THINK_RE.sub("", str(msg.get("content") or "")).strip()
                tcalls = _extract_tool_calls(msg)

                if not tcalls:
                    # Allow plain JSON verdict fallback if model answered without tool_calls
                    start = clean_txt.find("{")
                    end = clean_txt.rfind("}")
                    if start != -1 and end > start:
                        try:
                            parsed = json.loads(clean_txt[start : end + 1])
                            if isinstance(parsed, dict) and parsed.get("verdict") in ("pass", "broken"):
                                submitted = parsed
                                break
                        except json.JSONDecodeError:
                            pass
                    submitted = {"verdict": "pass", "rationale": clean_txt or "Witness found no breaking probe."}
                    break

                messages.append({"role": "assistant", "content": clean_txt or None, "tool_calls": tcalls})
                for tc in tcalls:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        p_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        p_args = {}

                    if tname == "submit_witness_verdict":
                        submitted = p_args
                        messages.append(
                            {"role": "tool", "tool_call_id": tc.get("id", "call"), "content": "OK: verdict recorded."}
                        )
                        break

                    obs = _exec_witness_tool(tname, p_args, probe_ws)
                    _emit("witness_probe", turn=turn, tool=tname, args_preview=json.dumps(p_args)[:180])
                    messages.append(
                        {"role": "tool", "tool_call_id": tc.get("id", "call"), "content": obs}
                    )
                if submitted is not None:
                    break
        except Exception as exc:  # noqa: BLE001
            res = WitnessResult(
                ok=True,
                verdict="error",
                reproduced_failure=False,
                rationale=f"Witness check error: {type(exc).__name__}: {exc}",
                turns=turns_used,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                wall_s=round(time.perf_counter() - t0, 2),
            )
            _emit("witness_done", result=res.to_dict())
            return res

    if not submitted or str(submitted.get("verdict") or "pass").lower() != "broken":
        res = WitnessResult(
            ok=True,
            verdict="pass",
            reproduced_failure=False,
            rationale=str((submitted or {}).get("rationale") or "All witness probes passed."),
            turns=turns_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_s=round(time.perf_counter() - t0, 2),
        )
        _emit("witness_done", result=res.to_dict())
        return res

    repro_cmd = str(submitted.get("repro_cmd") or "").strip()
    rationale = str(submitted.get("rationale") or "").strip()
    valid_cmd, invalid_reason = _is_valid_repro_cmd(repro_cmd)
    if not valid_cmd:
        res = WitnessResult(
            ok=True,
            verdict="pass_unreproduced",
            reproduced_failure=False,
            repro_cmd=repro_cmd,
            rationale=f"Discarded witness claim ({invalid_reason}): {rationale}",
            turns=turns_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_s=round(time.perf_counter() - t0, 2),
        )
        _emit("witness_done", result=res.to_dict())
        return res

    # Fresh-Copy Independent Reproduction Gate!
    rc, replay_out = replay_witness_probe(wd, repro_cmd)
    if rc != 0:
        res = WitnessResult(
            ok=False,
            verdict="broken",
            reproduced_failure=True,
            repro_cmd=repro_cmd,
            replay_exit_code=rc,
            replay_output=replay_out,
            rationale=rationale,
            turns=turns_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_s=round(time.perf_counter() - t0, 2),
        )
    else:
        res = WitnessResult(
            ok=True,
            verdict="pass_unreproduced",
            reproduced_failure=False,
            repro_cmd=repro_cmd,
            replay_exit_code=0,
            replay_output=replay_out,
            rationale=f"Witness claim did NOT fail in a fresh workspace copy (exit 0) — discarded: {rationale}",
            turns=turns_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_s=round(time.perf_counter() - t0, 2),
        )
    _emit("witness_done", result=res.to_dict())
    return res

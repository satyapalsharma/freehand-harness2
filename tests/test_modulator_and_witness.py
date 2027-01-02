"""Unit & end-to-end tests for `fh2 v1.2` Modulator runtime rules and Adversarial Witness Check."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from fh2.freehand_orchestrator import FreeHandOrchestrator, SoloFreeHandBackend
from fh2.modulator import (
    ModulatorSession,
    check_truncated_write,
    detect_workspace_stacks,
    format_missing_path_error,
    normalize_test_command,
)
from fh2.quorum import QuorumStore
from fh2.qwen_worker import CodingChunk, QwenCodingWorker
from fh2.system_one import SystemOneEngine
from fh2.witness import run_witness_check


def test_missing_path_nearby_discovery(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "billing.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "invoices.py").write_text("y = 2\n", encoding="utf-8")

    msg = format_missing_path_error(tmp_path, "src/invocies_typo.py")
    assert "ERROR: file not found: src/invocies_typo.py" in msg
    assert "[MODULATOR · missing-path]" in msg
    assert "billing.py" in msg and "invoices.py" in msg


def test_recover_truncated_write_across_languages() -> None:
    # 1. Truncated TypeScript function reports exact opening `{` line
    ts_cut = "export function sum(a: number, b: number) {\n  if (a > 0) {\n    return a + b;\n"
    ts_msg = check_truncated_write("src/math.ts", ts_cut)
    assert ts_msg is not None
    assert "unclosed `{` opened at line 2" in ts_msg
    assert check_truncated_write("src/math.ts", ts_cut + "  }\n}\n") is None

    # 2. Rust lifetimes `'a` do NOT trigger false unclosed-quote alarms
    rs_valid = "pub fn first<'a>(x: &'a str, _y: &'a str) -> &'a str {\n    x\n}\n"
    assert check_truncated_write("src/lib.rs", rs_valid) is None
    rs_cut = "pub fn first<'a>(x: &'a str) -> &'a str {\n    x\n"
    rs_msg = check_truncated_write("src/lib.rs", rs_cut)
    assert rs_msg is not None and "line 1" in rs_msg

    # 3. Python dangling header & unclosed paren
    py_cut = "def compute(items):\n"
    py_msg = check_truncated_write("calc.py", py_cut)
    assert py_msg is not None and "ends mid-block" in py_msg

    # 4. JSON truncation vs JSONC tolerance
    assert check_truncated_write("cfg.json", '{"ok": [1, 2') is not None
    assert check_truncated_write("tsconfig.json", "{\n  // comment\n  \"strict\": true,\n}\n") is None


def test_stack_detection_typecheck_gate_and_max_doses(tmp_path: Path) -> None:
    (tmp_path / "tsconfig.json").write_text('{"compilerOptions": {"strict": true}}\n', encoding="utf-8")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "demo"\n', encoding="utf-8")
    (tmp_path / "manage.py").write_text("# django\n", encoding="utf-8")

    stacks = detect_workspace_stacks(tmp_path)
    assert {"typescript", "rust", "django"} <= set(stacks)

    mod = ModulatorSession.for_workspace(tmp_path)
    notes = mod.on_file_written("src/index.ts", "export const x: number = 1;\n")
    assert any("ts-typecheck-before-finish" in n for n in notes)

    # Attempting to finish after running only `npm test` (no typecheck) holds finish ONCE (max_doses=1)
    mod.on_cmd_result("npm test", 0, "PASS")
    refusals_1 = mod.check_finish_gates({"src/index.ts"})
    assert any("ts-typecheck-before-finish" in r for r in refusals_1)
    # Second attempt is NOT blocked (max_doses=1 safety cap)
    assert mod.check_finish_gates({"src/index.ts"}) == []

    # Re-editing and running `npx tsc --noEmit` clears the obligation cleanly
    mod2 = ModulatorSession.for_workspace(tmp_path)
    mod2.on_file_written("src/index.ts", "export const x: number = 2;\n")
    mod2.on_cmd_result("npx tsc --noEmit", 0, "")
    assert mod2.check_finish_gates({"src/index.ts"}) == []


def test_pytest_empty_selection_and_green_checkpoint_regression(tmp_path: Path) -> None:
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    mod = ModulatorSession.for_workspace(tmp_path)

    # Equivalent pytest launchers normalize to one checkpoint key
    assert normalize_test_command("python3 -m pytest tests/test_api.py") == "pytest tests/test_api.py"
    assert normalize_test_command("uv run pytest tests/test_api.py") == "pytest tests/test_api.py"

    # Empty pytest selection triggers warning and does NOT record a green checkpoint
    empty_notes = mod.on_cmd_result("pytest -k test_missing", 5, "collected 0 items\nno tests ran in 0.01s")
    assert any("pytest-empty-selection" in n for n in empty_notes)
    assert "pytest -k test_missing" not in mod.checkpoints

    # Turn 1 passes, Turn 2 regresses via `uv run pytest` -> finish gate holds once!
    mod.on_cmd_result("python3 -m pytest tests/test_api.py", 0, "3 passed in 0.04s")
    mod.on_cmd_result("uv run pytest tests/test_api.py", 1, "1 failed, 2 passed")
    held = mod.check_finish_gates({"api.py"})
    assert len(held) == 1 and "green-checkpoint" in held[0]
    assert mod.check_finish_gates({"api.py"}) == []  # max_doses=1


def test_diff_hygiene_detects_conflicts_only_locks_and_orig_files(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(tmp_path), check=True)
    (tmp_path / "app.test.js").write_text("test('ok', () => {});\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.test.js"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=str(tmp_path), check=True)

    (tmp_path / "app.test.js").write_text(
        "<<<<<<< HEAD\ntest.only('focus', () => {});\n>>>>>>> branch\n",
        encoding="utf-8",
    )
    (tmp_path / "app.test.js.orig").write_text("backup\n", encoding="utf-8")

    mod = ModulatorSession.for_workspace(tmp_path)
    held = mod.check_finish_gates({"app.test.js"})
    assert len(held) == 1
    assert "Merge conflict marker" in held[0]
    assert "Focused test lock" in held[0]
    assert "app.test.js.orig" in held[0]


class _FlawedThenFixedBuilderBackend:
    """Chunk 1 writes `safe_div` missing `b == 0`; Chunk 2 (after Witness repro) fixes `b == 0`."""

    def __init__(self) -> None:
        self.chunk_writes = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
    ) -> dict[str, Any]:
        last = messages[-1]
        if last.get("role") == "user":
            self.chunk_writes += 1
            if self.chunk_writes == 1:
                code = "def safe_div(a: float, b: float):\n    return a / b\n"
            else:
                code = "def safe_div(a: float, b: float):\n    return None if b == 0 else a / b\n"
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "w1",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps({"path": "math_util.py", "content": code}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 90, "completion_tokens": 30},
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": "Applied safe_div update."}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 12},
        }


class _AdversarialZeroDivWitnessBackend:
    """Witness that probes `safe_div(10, 0) is None` and catches the missing zero-division guard."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
    ) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "wv1",
                                "type": "function",
                                "function": {
                                    "name": "submit_witness_verdict",
                                    "arguments": json.dumps(
                                        {
                                            "verdict": "broken",
                                            "repro_cmd": "python3 -c 'import math_util; assert math_util.safe_div(10, 0) is None'",
                                            "rationale": "safe_div(10, 0) raises ZeroDivisionError instead of returning None.",
                                        }
                                    ),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 80, "completion_tokens": 25},
        }


class _HallucinatingWitnessBackend:
    """Witness that claims `broken` with a probe that actually PASSES (exit 0) in a clean copy."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
    ) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "wv_fake",
                                "type": "function",
                                "function": {
                                    "name": "submit_witness_verdict",
                                    "arguments": json.dumps(
                                        {
                                            "verdict": "broken",
                                            "repro_cmd": "python3 -c 'assert 2 + 2 == 4'",
                                            "rationale": "Hallucinated bug that does not actually fail.",
                                        }
                                    ),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
        }


def test_witness_fresh_copy_discards_unreproduced_hallucinations(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True)
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.py"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=str(repo), check=True)
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")

    wres = run_witness_check(
        workdir=repo,
        task="Set x = 2 in a.py",
        witness_backend=_HallucinatingWitnessBackend(),
    )
    assert wres.ok is True
    assert wres.reproduced_failure is False
    assert wres.verdict == "pass_unreproduced"


def test_e2e_orchestrator_witness_catches_and_repairs_edge_case(tmp_path: Path) -> None:
    state_dir = tmp_path / ".fh2"
    repo = tmp_path / "math_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True)
    (repo / "math_util.py").write_text("def safe_div(a, b):\n    return 0\n", encoding="utf-8")
    subprocess.run(["git", "add", "math_util.py"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=str(repo), check=True)

    store = QuorumStore(state_dir)
    worker = QwenCodingWorker(_FlawedThenFixedBuilderBackend(), store.active_harness_dir)
    orch = FreeHandOrchestrator(
        frontier_backend=SoloFreeHandBackend(),
        worker=worker,
        system_one=SystemOneEngine(),
        quorum_store=store,
        state_dir=state_dir,
        enable_witness=True,
        witness_backend=_AdversarialZeroDivWitnessBackend(),
    )

    res = orch.run(
        task="Implement `safe_div(a, b)` in `math_util.py` returning `a / b`, or `None` when `b == 0`.",
        workdir=repo,
        # Notice baseline verify only checks `6 / 2 == 3` — Witness catches `b == 0`!
        default_verify_cmd="python3 -c 'import math_util; assert math_util.safe_div(6, 2) == 3'",
    )
    assert res.ok is True
    assert res.meter["witness_checks"] == 1
    assert res.meter["witness_failures_caught"] == 1
    assert res.meter["chunks_dispatched"] == 2
    assert "None if b == 0" in (repo / "math_util.py").read_text(encoding="utf-8")


def test_worker_missing_path_feeds_nearby_files_in_trajectory(tmp_path: Path) -> None:
    state_dir = tmp_path / ".fh2"
    store = QuorumStore(state_dir)
    (tmp_path / "real_target.py").write_text("VAL = 42\n", encoding="utf-8")

    class _TypoReadBackend:
        def __init__(self) -> None:
            self.turn = 0

        def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
            self.turn += 1
            if self.turn == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "r1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": "typo_target.py"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 15},
                }
            return {
                "choices": [{"message": {"role": "assistant", "content": "Found real_target.py."}}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 10},
            }

    worker = QwenCodingWorker(_TypoReadBackend(), store.active_harness_dir)
    cres = worker.execute_chunk(
        CodingChunk(
            chunk_id="c-typo",
            title="Test missing-path nearby hint",
            instruction="Inspect target file",
            workdir=str(tmp_path),
            max_turns=3,
        )
    )
    assert cres.ok is True
    assert "[MODULATOR · missing-path]" in cres.trajectory
    assert "real_target.py" in cres.trajectory

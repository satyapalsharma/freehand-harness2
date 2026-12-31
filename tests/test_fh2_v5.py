"""Unit tests for fh2 v5:
- True Microsoft FreeHand Low-Interference Frontier Orchestrator (Option A)
- Self-editable `transcript.json` re-read & 3-tier token meter
- Passive local LFM3-1.7B drift watchdog (`decide_drift_watchdog`) waking FreeHand ONLY on drift
- Hardened `CarbonFileBridgeConsultant` (`advice`/`answer`/`response`/`content` schema resilience)
- `CarbonBridgeFreeHandBackend` file-queue protocol
- `fh2 vote` quorum casting through FreeHand
- SWE-bench Podman v2 targeted evaluator command builder
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "benchmarks"))

import run_swebench_verified_50 as swe_runner
from fh2.freehand_orchestrator import (
    CallbackFreeHandBackend,
    CarbonBridgeFreeHandBackend,
    FreeHandOrchestrator,
    FreeHandTurnRequest,
)
from fh2.frontier_consult import CarbonFileBridgeConsultant, make_consult_request
from fh2.quorum import QuorumStore
from fh2.qwen_worker import CodingChunk, QwenCodingWorker
from fh2.system_one import HeuristicSystemOneBackend, SystemOneEngine


class _ScriptedQwenBackend:
    """Deterministic fake Qwen4 backend for testing FreeHand v5 dispatch, sleep, and drift steering."""

    def __init__(self, turns: list[tuple[dict[str, Any], int, int]]):
        self._turns = list(turns)
        self.calls = 0
        self.prompt_tools_mode = False
        self.seen_messages: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        self.calls += 1
        self.seen_messages.append(list(messages))
        if self._turns:
            msg, pt, ct = self._turns.pop(0)
        else:
            msg, pt, ct = {"role": "assistant", "content": "Done."}, 120, 20
        return {
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct},
        }


def _init_git_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@fh2.dev"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "fh2"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return repo


def test_hardened_consult_bridge_accepts_flexible_keys(tmp_path: Path) -> None:
    qdir = tmp_path / "q"
    bridge = CarbonFileBridgeConsultant(qdir, poll_timeout_s=5.0, poll_interval_s=0.05)

    for key in ("advice", "answer", "response", "content"):
        req = make_consult_request(
            chunk_id=f"c-{key}",
            question="Why failing?",
            error_or_snippet="ZeroDivisionError",
            tried_so_far="checked divisor",
            workdir=str(tmp_path),
            turn=4,
        )

        def _writer(rid: str = req.request_id, k: str = key) -> None:
            time.sleep(0.08)
            (qdir / f"resp_{rid}.json").write_text(
                json.dumps({"request_id": rid, k: f"Fix via {k}!", "tokens_est": 42}),
                encoding="utf-8",
            )

        t = threading.Thread(target=_writer)
        t.start()
        resp = bridge.consult(req)
        t.join()
        assert resp.ok is True
        assert resp.advice == f"Fix via {key}!"
        assert resp.completion_tokens == 42
        assert resp.prompt_tokens > 0


def test_system1_drift_watchdog_decisions() -> None:
    sys1 = SystemOneEngine(HeuristicSystemOneBackend())

    # 1. Early healthy exploration -> keep FreeHand asleep!
    d_healthy = sys1.decide_drift_watchdog(
        problem_digest="Fix off-by-one bug in parser",
        plan_summary="Edit parser.py line 40",
        recent_actions=["read_file(parser.py)", "run_cmd(pytest)"],
        modified_files=["parser.py"],
        diff_summary="+ return x + 1",
        recent_errors=0,
        turn=4,
        max_turns=14,
        repeated_loop=False,
    )
    assert d_healthy.choice == "healthy_progress"

    # 2. Repeated loop / read-only wandering past mid-budget -> wake FreeHand!
    d_drift = sys1.decide_drift_watchdog(
        problem_digest="Fix off-by-one bug in parser",
        plan_summary="Edit parser.py line 40",
        recent_actions=["read_file(a.py)", "read_file(a.py)"],
        modified_files=[],
        diff_summary="",
        recent_errors=2,
        turn=9,
        max_turns=14,
        repeated_loop=True,
    )
    assert d_drift.choice == "wake_freehand_drift"

    # 3. Edits present & tests green -> ready for signoff!
    d_ready = sys1.decide_drift_watchdog(
        problem_digest="Fix off-by-one bug in parser",
        plan_summary="Edit parser.py line 40",
        recent_actions=["edit_file(parser.py)", "run_cmd(pytest)"],
        modified_files=["parser.py"],
        diff_summary="+ return x + 1",
        recent_errors=0,
        turn=6,
        max_turns=14,
        tests_green=True,
    )
    assert d_ready.choice == "ready_for_signoff"


def test_freehand_v5_zero_interference_and_self_editable_transcript(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    state_dir = tmp_path / ".fh2"
    store = QuorumStore(state_dir)
    sys1 = SystemOneEngine(HeuristicSystemOneBackend())

    # Qwen4 cleanly edits app.py on turn 1 and finishes on turn 2 -> 0 drift wakeups!
    qwen_backend = _ScriptedQwenBackend(
        [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc1",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps(
                                    {
                                        "path": "app.py",
                                        "old_text": "return a - b",
                                        "new_text": "return a + b",
                                    }
                                ),
                            },
                        }
                    ],
                },
                2000,
                150,
            ),
            ({"role": "assistant", "content": "Fixed add() to return a + b."}, 2400, 60),
        ]
    )
    worker = QwenCodingWorker(qwen_backend, store.active_harness_dir)

    seen_transcripts: list[int] = []

    def _frontier_cb(req: FreeHandTurnRequest) -> dict[str, Any]:
        seen_transcripts.append(len(req.transcript))
        if req.turn == 1:
            return {
                "action": "dispatch",
                "title": "Fix add bug",
                "instruction": "Change `return a - b` to `return a + b` in app.py",
                "files": ["app.py"],
                "max_turns": 8,
            }
        if req.turn == 2:
            # Test genuine FreeHand self-editable transcript.json compaction via bash!
            compact_cmd = (
                f"python3 -c \"import json, pathlib; p=pathlib.Path({req.transcript_path!r}); "
                "d=json.loads(p.read_text()); p.write_text(json.dumps(d[-1:]))\""
            )
            return {"action": "bash", "cmd": compact_cmd}
        if req.turn == 3:
            # After compacting to 1 item + assistant + bash obs = 3 messages (instead of 5)
            return {
                "action": "vote",
                "component": "guardrails",
                "feature": "verify_math_ops",
                "proposal": "Always run a quick smoke assert after arithmetic fixes.",
            }
        return {"action": "done", "summary": "Verified app.py fix and cast harness vote."}

    orch = FreeHandOrchestrator(
        frontier_backend=CallbackFreeHandBackend(_frontier_cb),
        worker=worker,
        system_one=sys1,
        quorum_store=store,
        state_dir=state_dir,
        max_orchestrator_turns=6,
    )
    res = orch.run(task="Fix add(a, b) in app.py", workdir=repo, difficulty="easy")
    assert res.ok is True
    assert "return a + b" in (repo / "app.py").read_text(encoding="utf-8")
    assert res.meter["chunks_dispatched"] == 1
    assert res.meter["drift_wakeups"] == 0  # FreeHand stayed asleep during clean Qwen4 run!
    assert res.meter["votes_cast"] == 1
    assert res.meter["qwen_total_tokens"] == 4610
    assert res.meter["frontier_tokens_saved_pct"] > 50.0
    # Verify FreeHand transcript self-compaction took effect on turn 3!
    assert seen_transcripts[2] <= 3


def test_freehand_v5_passive_drift_wakeup_and_live_steer(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    state_dir = tmp_path / ".fh2"
    store = QuorumStore(state_dir)
    sys1 = SystemOneEngine(HeuristicSystemOneBackend())

    # Qwen4 repeats the same failing read/cmd 3 times -> LFM3 watchdog wakes FreeHand -> FreeHand steers -> Qwen4 edits!
    qwen_backend = _ScriptedQwenBackend(
        [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_cmd", "arguments": json.dumps({"command": "false"})}}],
                },
                1500,
                40,
            ),
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "run_cmd", "arguments": json.dumps({"command": "false"})}}],
                },
                1700,
                40,
            ),
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "run_cmd", "arguments": json.dumps({"command": "false"})}}],
                },
                1900,
                40,
            ),
            # Turn 4: after FreeHand steer injection, Qwen4 edits app.py and finishes!
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c4",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps(
                                    {"path": "app.py", "old_text": "return a - b", "new_text": "return a + b"}
                                ),
                            },
                        }
                    ],
                },
                2100,
                90,
            ),
            ({"role": "assistant", "content": "Applied steered fix."}, 2300, 30),
        ]
    )
    worker = QwenCodingWorker(qwen_backend, store.active_harness_dir)

    drift_alerts_seen: list[dict[str, Any]] = []

    def _frontier_cb(req: FreeHandTurnRequest) -> dict[str, Any]:
        if req.mode == "drift_wakeup":
            drift_alerts_seen.append(req.drift_alert or {})
            return {"action": "steer", "guidance": "Stop running `false`; edit `app.py` to change `-` to `+`."}
        if req.turn == 1:
            return {"action": "dispatch", "title": "Fix add", "instruction": "Fix app.py", "max_turns": 8}
        return {"action": "done", "summary": "Recovered from drift via live FreeHand steer!"}

    orch = FreeHandOrchestrator(
        frontier_backend=CallbackFreeHandBackend(_frontier_cb),
        worker=worker,
        system_one=sys1,
        quorum_store=store,
        state_dir=state_dir,
        max_orchestrator_turns=4,
    )
    res = orch.run(task="Fix add(a, b) in app.py", workdir=repo, difficulty="medium")
    assert res.ok is True
    assert len(drift_alerts_seen) == 1
    assert res.meter["drift_wakeups"] == 1
    assert res.meter["steers_sent"] == 1
    assert "return a + b" in (repo / "app.py").read_text(encoding="utf-8")
    # Confirm steer message was actually injected into Qwen4's turn 4 context
    assert any("FREEHAND ORCHESTRATOR STEER" in str(m.get("content", "")) for m in qwen_backend.seen_messages[3])


def test_carbon_bridge_freehand_backend_queue(tmp_path: Path) -> None:
    qdir = tmp_path / "fh_q"
    backend = CarbonBridgeFreeHandBackend(qdir, poll_timeout_s=5.0, poll_interval_s=0.05)
    req = FreeHandTurnRequest(
        session_id="fh5-test",
        turn=1,
        mode="orchestrate",
        system_prompt="Minimal prompt",
        transcript=[{"role": "user", "content": "Solve bug"}],
        transcript_path=str(tmp_path / "transcript.json"),
        workdir=str(tmp_path),
        meter_line="[meter turn=1]",
    )

    def _responder() -> None:
        time.sleep(0.08)
        resp_p = qdir / "resp_fh5-test_t01.json"
        resp_p.write_text(
            json.dumps({"action": "dispatch", "title": "T1", "instruction": "Fix X", "tokens_est": 65}),
            encoding="utf-8",
        )

    t = threading.Thread(target=_responder)
    t.start()
    resp = backend.step(req)
    t.join()
    assert resp.ok is True
    assert resp.action["action"] == "dispatch"
    assert resp.completion_tokens == 65


def test_swebench_v2_targeted_eval_commands() -> None:
    dj_cmd = swe_runner.build_targeted_eval_command(
        "django/django",
        ["tests/admin_scripts/tests.py"],
        ["test_skip_checks (admin_scripts.tests.ManageRunserver)"],
    )
    assert "admin_scripts.tests.ManageRunserver.test_skip_checks" in dj_cmd

    py_cmd = swe_runner.build_targeted_eval_command(
        "pytest-dev/pytest",
        ["testing/logging/test_fixture.py"],
        ["testing/logging/test_fixture.py::test_clear_for_call_stage"],
    )
    assert "python3 -m pytest -q -W ignore -p no:hypothesispytest -p pytester" in py_cmd
    assert "-o addopts=''" not in py_cmd
    assert "test_clear_for_call_stage" in py_cmd

    # Django docstring P2P labels fall back cleanly to module name from test_files
    dj_doc = swe_runner.build_targeted_eval_command(
        "django/django",
        ["tests/custom_pk/tests.py"],
        [
            "New objects can be created both with pk and the custom name",
            "test_auto_field_subclass_create (custom_pk.tests.CustomPKTests)",
        ],
    )
    assert "custom_pk.tests.CustomPKTests.test_auto_field_subclass_create" in dj_doc
    assert "custom_pk" in dj_doc
    assert "New objects can be created" not in dj_doc

    # Pytest space-corrupted node IDs fall back cleanly to test file
    py_corrupt = swe_runner.build_targeted_eval_command(
        "pytest-dev/pytest",
        ["testing/test_mark.py"],
        ["testing/test_mark.py::test_keyword_option_wrong_arguments[or"],
    )
    assert "testing/test_mark.py" in py_corrupt
    assert "[or" not in py_corrupt


def test_v51_bash_compaction_turn4_nudge_and_hygiene(tmp_path: Path) -> None:
    # 1. Warnings summary stripping in FreeHandOrchestrator._compact_bash_output
    noisy = (
        ".... [100%]\n"
        "=============================== warnings summary ===============================\n"
        + ("DeprecationWarning: noisy\n" * 40)
        + "-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html\n"
        "4 passed in 1.23s\n"
    )
    compact = FreeHandOrchestrator._compact_bash_output(noisy, max_chars=500)
    assert "warnings summary omitted" in compact
    assert "4 passed in 1.23s" in compact
    assert len(compact) <= 500

    # 2. Turn-4 edit_by_turn_4_nudge triggers automatically when 0 edits by turn 4
    repo = _init_git_repo(tmp_path)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_app.py").write_text("assert True\n", encoding="utf-8")
    state_dir = tmp_path / ".fh2"
    store = QuorumStore(state_dir)

    read_call = lambda i: (
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"r{i}",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "app.py"})},
                }
            ],
        },
        500,
        20,
    )
    qwen_backend = _ScriptedQwenBackend(
        [
            read_call(1),
            read_call(2),
            read_call(3),
            read_call(4),
            # Turn 5: worker receives edit_by_turn_4_nudge and edits app.py!
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "e5",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps(
                                    {"path": "app.py", "old_text": "return a - b", "new_text": "return a + b"}
                                ),
                            },
                        }
                    ],
                },
                700,
                50,
            ),
            ({"role": "assistant", "content": "Fixed."}, 800, 15),
        ]
    )
    worker = QwenCodingWorker(qwen_backend, store.active_harness_dir)
    res = worker.execute_chunk(
        CodingChunk(
            chunk_id="c-t4",
            title="Fix add",
            instruction="Fix app.py",
            workdir=str(repo),
            target_files=["app.py"],
            max_turns=8,
        )
    )
    assert res.ok is True
    assert any("edit_by_turn_4_nudge" in str(m.get("content", "")) for m in qwen_backend.seen_messages[4])

"""Unit tests for `fh2 v2` upgrades: Adaptive Router, Blind Workspace Auditor,
Multi-Component Quorum Evolution (Skills & Scripts + Deduplication), and Worker Stop Gates."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fh2.critic import (
    ADVERSARIAL_SELF_TEST_SKILL,
    WORKSPACE_SANITY_SCRIPT,
    audit_workspace_blind,
    critic_cast_v2_votes,
    extract_deliverable_candidates,
)
from fh2.quorum import QuorumStore
from fh2.qwen_worker import (
    CodingChunk,
    QwenCodingWorker,
    _compact_old_tool_outputs,
    _extract_tool_calls,
    _resolve_turn_budget,
)
from fh2.router import route_task
from fh2.surface import QWEN_CODING_SURFACE
from harness2.core import tree as harness_tree


class _UntestedStopSimBackend:
    """Simulates Qwen4 writing a file and trying to stop BEFORE running any verification command."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
    ) -> dict[str, Any]:
        self.calls += 1
        last = messages[-1]
        content = str(last.get("content") or "")

        if self.calls == 1:
            # First turn: tries a bad edit_file to exercise closest-lines hint
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "app.py",
                                                "old_text": "def compute_total(items):\n    return 0",
                                                "new_text": "def compute_total(items):\n    return sum(items)",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25},
            }

        if self.calls == 2:
            # Verify edit_file returned Closest lines hint!
            assert "Closest lines in `app.py`" in content, content
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c2",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "report.json",
                                                "content": '{"total": 42}\n',
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 140, "completion_tokens": 25},
            }

        if self.calls == 3:
            # Tries to stop immediately WITHOUT running `run_cmd`!
            return {
                "choices": [{"message": {"role": "assistant", "content": "Wrote report.json."}}],
                "usage": {"prompt_tokens": 160, "completion_tokens": 10},
            }

        if self.calls == 4:
            # Blocked by `require_verify_run` gate -> runs verification via `run_cmd`
            assert "[Verification gate]" in content, content
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c4",
                                    "type": "function",
                                    "function": {
                                        "name": "run_cmd",
                                        "arguments": json.dumps(
                                            {"command": "python3 -m json.tool report.json"}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 190, "completion_tokens": 20},
            }

        return {
            "choices": [{"message": {"role": "assistant", "content": "Verified report.json output."}}],
            "usage": {"prompt_tokens": 210, "completion_tokens": 12},
        }


class FH2V2UpgradeTests(unittest.TestCase):
    def test_01_adaptive_router_tiers(self) -> None:
        p_easy = route_task("Convert data.csv into data.parquet.", difficulty="easy", category="data-science")
        self.assertEqual(p_easy.tier, "fast_exec")
        self.assertEqual(p_easy.reasoning_effort, "off")
        self.assertEqual(p_easy.max_tokens, 3072)
        self.assertEqual(_resolve_turn_budget(1, "off", 3072, p_easy.reasoning_schedule, None), ("off", 3072))

        p_med = route_task("Recover truncated SQLite WAL records.", difficulty="medium", category="debugging")
        self.assertEqual(p_med.tier, "structured_eng")
        self.assertEqual(p_med.reasoning_effort, "low")
        self.assertEqual(_resolve_turn_budget(1, "low", 4096, p_med.reasoning_schedule, None), ("low", 2048))
        self.assertEqual(_resolve_turn_budget(3, "low", 4096, p_med.reasoning_schedule, None), ("off", 4096))

        p_hard = route_task("Perform linear cryptanalysis on FEAL cipher.", difficulty="hard", category="mathematics")
        self.assertEqual(p_hard.tier, "deep_algo")
        self.assertEqual(p_hard.reasoning_effort, "high")
        self.assertEqual(_resolve_turn_budget(1, "high", 4096, p_hard.reasoning_schedule, None), ("high", 2560))
        self.assertEqual(_resolve_turn_budget(3, "high", 4096, p_hard.reasoning_schedule, None), ("low", 4096))
        self.assertEqual(_resolve_turn_budget(5, "high", 4096, p_hard.reasoning_schedule, None), ("off", 4096))
        # Exhaustion cap overrides higher scheduled turns
        self.assertEqual(_resolve_turn_budget(2, "high", 4096, p_hard.reasoning_schedule, "low"), ("low", 2560))

        p_med_sat = route_task("Implement a weighted Max-SAT solver using backtracking.", difficulty="medium")
        self.assertEqual(p_med_sat.tier, "deep_algo")
        self.assertEqual(p_med_sat.reasoning_effort, "high")

    def test_04_thresholded_context_compaction_and_additive_hooks_merge(self) -> None:
        # Below threshold -> zero compaction (preserves KV cache prefix)
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "tool", "tool_call_id": "t1", "content": "A" * 2000},
            {"role": "assistant", "content": "ok"},
            {"role": "tool", "tool_call_id": "t2", "content": "B" * 2000},
            {"role": "assistant", "content": "ok"},
            {"role": "tool", "tool_call_id": "t3", "content": "C" * 2000},
            {"role": "assistant", "content": "ok"},
            {"role": "tool", "tool_call_id": "t4", "content": "D" * 2000},
        ]
        self.assertEqual(_compact_old_tool_outputs(msgs, token_threshold=9500), 0)
        # Exceeding threshold -> compacts only older tool outputs, preserves recent 6 messages
        msgs[2]["content"] = "X" * 40000
        compacted = _compact_old_tool_outputs(msgs, token_threshold=9500)
        self.assertEqual(compacted, 1)
        self.assertIn("...[compacted ", msgs[2]["content"])
        self.assertEqual(msgs[-1]["content"], "D" * 2000)

        # Additive hooks.json merge keeps PostToolUse ast_check.py intact while adding Stop hook
        tmp = Path(tempfile.mkdtemp(prefix="fh2-v3-hooks-"))
        try:
            store = QuorumStore(tmp / ".fh2")
            stop_patch = json.dumps(
                {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "python3 .fh2_harness/scripts/workspace_sanity.py ."}]}]}}
            )
            for i in range(4):
                out = store.cast_vote(
                    component="hooks",
                    feature="wire_workspace_sanity_stop_hook",
                    chunk_id=f"h-{i}",
                    patch_files={
                        "scripts/workspace_sanity.py": WORKSPACE_SANITY_SCRIPT,
                        "hooks.json": stop_patch,
                    },
                    proposal="Wire workspace_sanity.py into Stop hook.",
                )
            self.assertTrue(out.merged)
            tree = harness_tree.read_tree(QWEN_CODING_SURFACE, store.active_harness_dir)
            hooks_doc = json.loads(tree["hooks.json"])["hooks"]
            self.assertIn("PostToolUse", hooks_doc)
            self.assertIn("Stop", hooks_doc)
            # 5th identical vote is cleanly deduplicated
            dup = store.cast_vote(
                component="hooks",
                feature="wire_workspace_sanity_stop_hook",
                chunk_id="h-5",
                patch_files={
                    "scripts/workspace_sanity.py": WORKSPACE_SANITY_SCRIPT,
                    "hooks.json": stop_patch,
                },
                proposal="Wire workspace_sanity.py into Stop hook.",
            )
            self.assertFalse(dup.triggered_evolution)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_05_unclosed_xml_tool_call_parser_for_qwen4_rs(self) -> None:
        # `qwen4-rs` stops on `</tool_call>` and omits the closing tag
        msg = {
            "role": "assistant",
            "content": 'Thinking...\n<tool_call>\n{"name": "run_cmd", "arguments": {"command": "echo hi"}}',
        }
        calls = _extract_tool_calls(msg)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "run_cmd")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"command": "echo hi"})

    def test_02_worker_closest_lines_and_verification_stop_gate(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="fh2-v2-worker-"))
        try:
            ws = tmp / "ws"
            ws.mkdir(parents=True)
            (ws / "app.py").write_text(
                "def compute_total(values: list[int]) -> int:\n    return 0\n",
                encoding="utf-8",
            )
            backend = _UntestedStopSimBackend()
            worker = QwenCodingWorker(backend, tmp / "harness")
            chunk = CodingChunk(
                chunk_id="v2-gate-1",
                title="Generate report.json",
                instruction="Write report.json and verify it.",
                workdir=str(ws),
                expected_files=["report.json"],
                require_verify_run=True,
                max_turns=8,
            )
            res = worker.execute_chunk(chunk)
            self.assertTrue(res.ok)
            self.assertGreaterEqual(res.hook_blocks, 1)
            self.assertEqual(backend.calls, 5)
            self.assertTrue((ws / "report.json").is_file())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_03_blind_auditor_and_multi_component_quorum_evolution_with_dedup(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="fh2-v2-critic-"))
        try:
            state_dir = tmp / ".fh2"
            ws = tmp / "app"
            ws.mkdir(parents=True)
            subprocess.run(["git", "init", "-q"], cwd=str(ws), check=True)
            (ws / "tmp_debug.py").write_text("x = 1\n", encoding="utf-8")
            (ws / "bad.json").write_text("{broken_json", encoding="utf-8")

            instr = f"Process logs and save summary to `{ws}/summary.txt` and create file named `bad.json`."
            expected = extract_deliverable_candidates(instr, ws, initial_files=set())
            self.assertIn(ws / "summary.txt", expected)

            traj = '[ACTION] write_file({"path": "bad.json"})\n[OBSERVATION]\nOK'
            audit = audit_workspace_blind(
                app_dir=ws,
                expected_deliverables=expected,
                initial_files=set(),
                trajectory=traj,
                turns=2,
                difficulty="medium",
                hit_max_turns=False,
            )
            self.assertTrue(audit.needs_followup)
            self.assertTrue(audit.untested_last_edit)
            self.assertTrue(audit.suspicious_fast_stop)
            self.assertIn(str(ws / "summary.txt"), audit.missing_deliverables)
            self.assertTrue(audit.malformed_files)
            self.assertIn("tmp_debug.py", audit.git_untracked_litter)

            store = QuorumStore(state_dir)
            # Cast 4 votes for c6 `adversarial_self_test` skill -> promotes v0 -> v1 + auto-triggers in guardrails!
            for idx in range(1, 5):
                out = store.cast_vote(
                    component="skills",
                    feature="adversarial_self_test",
                    chunk_id=f"c-{idx}",
                    patch_files={"skills/adversarial_self_test/SKILL.md": ADVERSARIAL_SELF_TEST_SKILL},
                    proposal="Install adversarial_self_test skill for boundary checking.",
                )
            self.assertTrue(out.merged)
            self.assertEqual(out.new_version, 1)
            tree = harness_tree.read_tree(QWEN_CODING_SURFACE, store.active_harness_dir)
            self.assertIn("skills/adversarial_self_test/SKILL.md", tree)
            self.assertIn("adversarial_self_test", tree["guardrails.md"])

            # 5th identical vote is cleanly deduplicated (no redundant +0-char v2!)
            dup = store.cast_vote(
                component="skills",
                feature="adversarial_self_test",
                chunk_id="c-5",
                patch_files={"skills/adversarial_self_test/SKILL.md": ADVERSARIAL_SELF_TEST_SKILL},
                proposal="Install adversarial_self_test skill for boundary checking.",
            )
            self.assertFalse(dup.triggered_evolution)
            self.assertEqual(store.current_version(), 1)

            # Confirm critic_cast_v2_votes casts c7/c3 votes cleanly
            votes = critic_cast_v2_votes(
                store, task_name="demo", trajectory=traj, audit=audit, hit_max_turns=False
            )
            self.assertGreaterEqual(len(votes), 3)
            self.assertIsNotNone(WORKSPACE_SANITY_SCRIPT)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

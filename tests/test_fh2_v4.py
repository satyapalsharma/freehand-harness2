"""End-to-end verification tests for `fh2 v4`:
- Jev-style single-forward-pass logprobs decision model (`SinglePassLogprobBackend`)
- Native `/v1/systemone` client (`JevSystemOneBackend`)
- Cloudflare Clairic-style `p_null`-gated typed extraction (abstention vs slot decode)
- Worker `update_todos`, strict `read_only` capability sandboxing, `allowed_tools` pruning, and `[bounds]` guard
- Andorra-style typed multi-agent graph execution (`plan_build_verify`, revise loop, escalation, schemaVersion:4 JSON)
- Zero-leakage error-state SFT dataset exporter
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from fh2.frontier_consult import CallbackFrontierConsultant, CarbonFileBridgeConsultant, make_consult_request
from fh2.graph import (
    GraphRunner,
    export_graph_json,
    get_graph_template,
    load_graph_json,
)
from fh2.qwen_worker import CodingChunk, QwenCodingWorker
from fh2.system_one import (
    JevSystemOneBackend,
    SinglePassLogprobBackend,
    SystemOneEngine,
    export_error_state_sft_dataset,
)


def _start_mock_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    host, port = srv.server_address
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://{host}:{port}"


class ScriptedWorkerBackend:
    """Deterministic mock `ChatBackend` that records received tool schemas and yields scripted turns."""

    def __init__(self, handler_fn: Any):
        self.handler_fn = handler_fn
        self.calls: list[dict[str, Any]] = []
        self.prompt_tools_mode = False

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
    ) -> dict[str, Any]:
        tool_names = [t["function"]["name"] for t in tools]
        idx = len(self.calls)
        self.calls.append(
            {
                "idx": idx,
                "tool_names": tool_names,
                "reasoning_effort": reasoning_effort,
                "messages": list(messages),
            }
        )
        msg = self.handler_fn(idx, messages, tool_names)
        return {
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 40},
        }


class TestFH2V4(unittest.TestCase):
    def test_single_pass_logprobs_decision_and_deferral(self) -> None:
        recorded: list[dict[str, Any]] = []

        class MockLlamaHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                recorded.append(body)
                if "messages" in body:
                    prompt = body["messages"][-1]["content"]
                else:
                    prompt = body.get("prompt", "")
                if "AMBIGUOUS_CASE" in prompt:
                    top_lp_list = [{"token": "A", "logprob": -0.71}, {"token": "B", "logprob": -0.72}, {"token": "C", "logprob": -2.5}]
                else:
                    top_lp_list = [{"token": "A", "logprob": -3.1}, {"token": "B", "logprob": -2.4}, {"token": "C", "logprob": -0.05}]
                out = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "C"},
                            "logprobs": {"content": [{"token": "C", "logprob": -0.05, "top_logprobs": top_lp_list}]},
                        }
                    ]
                }
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv, base = _start_mock_server(MockLlamaHandler)
        try:
            eng = SystemOneEngine(
                SinglePassLogprobBackend(f"{base}/v1", model="lfm3-1.7b"),
                confidence_threshold=0.72,
            )
            dec = eng.decide(
                state="Hard cryptographic linear attack SAT solver",
                question="Choose tier:",
                options=["fast_exec", "structured_eng", "deep_algo"],
            )
            self.assertEqual(dec.choice, "deep_algo")
            self.assertGreater(dec.confidence, 0.85)
            self.assertFalse(dec.deferred)
            self.assertEqual(recorded[0]["max_tokens"], 1)
            self.assertEqual(recorded[0].get("logprobs") or recorded[0].get("top_logprobs"), 20)

            ambig = eng.decide(
                state="AMBIGUOUS_CASE",
                question="Choose tier:",
                options=["fast_exec", "structured_eng", "deep_algo"],
            )
            self.assertTrue(ambig.deferred)
            self.assertLess(ambig.confidence, 0.72)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_jev_systemone_http_backend(self) -> None:
        seen_paths: list[str] = []

        class MockJevHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                seen_paths.append(self.path)
                length = int(self.headers.get("Content-Length", "0"))
                _ = json.loads(self.rfile.read(length).decode("utf-8"))
                out = {
                    "choice": "tunnel_down",
                    "probabilities": {"transient_retry": 0.04, "logic_bug": 0.02, "tunnel_down": 0.94},
                    "confidence": 0.94,
                    "latency_ms": 11.4,
                }
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv, base = _start_mock_server(MockJevHandler)
        try:
            eng = SystemOneEngine(JevSystemOneBackend(base))
            res = eng.decide_recovery("HTTP Error 530: origin tunnel disconnected")
            self.assertEqual(seen_paths, ["/v1/systemone"])
            self.assertEqual(res.choice, "tunnel_down")
            self.assertAlmostEqual(res.confidence, 0.94, places=2)
            self.assertFalse(res.deferred)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_clairic_p_null_abstention_and_typed_extraction(self) -> None:
        slot_calls: list[str] = []

        class MockClairicLlamaHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = body["messages"][-1]["content"] if "messages" in body else body.get("prompt", "")
                last_turn = prompt.rsplit("<|im_start|>user", 1)[-1]
                if "[PRESENCE CHECK]" in last_turn:
                    if "`missing_secret`" in last_turn:
                        # Absent -> high p_null (N dominates Y)
                        out = {
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": "N"},
                                    "logprobs": {
                                        "content": [
                                            {
                                                "token": "N",
                                                "logprob": -0.05,
                                                "top_logprobs": [
                                                    {"token": "N", "logprob": -0.05},
                                                    {"token": "Y", "logprob": -3.5},
                                                ],
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    else:
                        # Present -> low p_null (Y dominates N)
                        out = {
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": "Y"},
                                    "logprobs": {
                                        "content": [
                                            {
                                                "token": "Y",
                                                "logprob": -0.04,
                                                "top_logprobs": [
                                                    {"token": "Y", "logprob": -0.04},
                                                    {"token": "N", "logprob": -3.8},
                                                ],
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                else:
                    slot_calls.append(last_turn)
                    if "`deliverable_paths`" in last_turn:
                        text = "report.json, summary.txt"
                    elif "`port`" in last_turn:
                        text = "18081"
                    else:
                        text = "true"
                    out = {"choices": [{"text": text, "message": {"role": "assistant", "content": text}}]}
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv, base = _start_mock_server(MockClairicLlamaHandler)
        try:
            eng = SystemOneEngine(
                SinglePassLogprobBackend(f"{base}/v1", model="lfm3-1.7b"),
                null_threshold=0.55,
            )
            fields = eng.extract(
                state="Write outputs to report.json and summary.txt on port 18081.",
                schema={
                    "deliverable_paths": "list",
                    "port": "number",
                    "missing_secret": "text",
                },
            )
            self.assertEqual(fields["deliverable_paths"].value, ["report.json", "summary.txt"])
            self.assertLess(fields["deliverable_paths"].p_null, 0.2)
            self.assertEqual(fields["port"].value, 18081)
            # Abstention check: missing_secret must be None AND must NOT trigger slot decode!
            self.assertTrue(fields["missing_secret"].abstained)
            self.assertIsNone(fields["missing_secret"].value)
            self.assertGreater(fields["missing_secret"].p_null, 0.8)
            self.assertEqual(len(slot_calls), 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_worker_update_todos_read_only_sandbox_and_tool_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness_dir = tmp_path / "harness"
            workdir = tmp_path / "app"
            workdir.mkdir()
            (workdir / "hello.txt").write_text("world\n", encoding="utf-8")

            def scripted(idx: int, messages: list[dict[str, Any]], tool_names: list[str]) -> dict[str, Any]:
                if idx == 0:
                    return {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "update_todos",
                                    "arguments": json.dumps(
                                        {
                                            "todos": [
                                                {"id": "1", "text": "Inspect hello.txt", "status": "completed"}
                                            ]
                                        }
                                    ),
                                },
                            },
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "hack.txt", "content": "nope"}),
                                },
                            },
                            {
                                "id": "c3",
                                "type": "function",
                                "function": {
                                    "name": "run_cmd",
                                    "arguments": json.dumps({"command": "echo bad > hack.txt"}),
                                },
                            },
                            {
                                "id": "c4",
                                "type": "function",
                                "function": {
                                    "name": "run_cmd",
                                    "arguments": json.dumps({"command": "cat hello.txt"}),
                                },
                            },
                        ],
                    }
                return {"role": "assistant", "content": "Read-only inspection finished."}

            backend = ScriptedWorkerBackend(scripted)
            worker = QwenCodingWorker(backend, harness_dir)
            chunk = CodingChunk(
                chunk_id="ro-test",
                title="Read-only inspection",
                instruction="Inspect hello.txt",
                workdir=str(workdir),
                read_only=True,
                allowed_tools=["read_file", "run_cmd", "update_todos"],
                max_turns=4,
            )
            res = worker.execute_chunk(chunk)
            self.assertTrue(res.ok)
            # Tool schema pruning & read-only enforcement
            self.assertEqual(set(backend.calls[0]["tool_names"]), {"read_file", "run_cmd", "update_todos"})
            self.assertFalse((workdir / "hack.txt").exists())
            self.assertIn("disabled in read_only sandbox mode", res.trajectory)
            self.assertIn("blocked in read_only sandbox mode", res.trajectory)
            self.assertIn("world", res.trajectory)
            self.assertEqual(len(res.todos), 1)
            self.assertEqual(res.todos[0]["status"], "completed")

    def test_worker_system1_bounds_early_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness_dir = tmp_path / "harness"
            workdir = tmp_path / "app"
            workdir.mkdir()

            def looping_script(idx: int, messages: list[dict[str, Any]], tool_names: list[str]) -> dict[str, Any]:
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"loop_{idx}",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps(
                                    {"path": "missing.py", "old_text": "a", "new_text": "b"}
                                ),
                            },
                        }
                    ],
                }

            worker = QwenCodingWorker(ScriptedWorkerBackend(looping_script), harness_dir)
            chunk = CodingChunk(
                chunk_id="bounds-loop",
                title="Looping worker",
                instruction="Edit missing file",
                workdir=str(workdir),
                max_turns=10,
                system_one=SystemOneEngine(),
            )
            res = worker.execute_chunk(chunk)
            self.assertFalse(res.ok)
            self.assertTrue(res.escalate_requested)
            # Stopped early (<=4 turns) instead of wasting all 10 turns!
            self.assertLessEqual(res.turns, 4)
            self.assertIn("[SYSTEM-1 BOUNDS]", res.trajectory)

    def test_graph_plan_build_verify_revise_then_pass_and_json_roundtrip(self) -> None:
        g = get_graph_template("plan_build_verify")
        exported = export_graph_json(g)
        self.assertEqual(exported["schemaVersion"], 4)
        reloaded = load_graph_json(exported)
        self.assertEqual(reloaded.name, g.name)
        self.assertEqual(set(reloaded.nodes.keys()), {"researcher", "builder", "test_fixer", "reviewer"})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness_dir = tmp_path / "harness"
            workdir = tmp_path / "proj"
            workdir.mkdir()

            builder_runs = {"count": 0}
            node_tool_schemas: dict[str, list[str]] = {}

            def graph_script(idx: int, messages: list[dict[str, Any]], tool_names: list[str]) -> dict[str, Any]:
                user_msg = messages[1]["content"]
                # Researcher turn
                if "Researcher" in user_msg:
                    node_tool_schemas["researcher"] = tool_names
                    return {"role": "assistant", "content": "Brief: create app.py printing OK."}

                # Builder turns
                if "Builder" in user_msg:
                    node_tool_schemas["builder"] = tool_names
                    if len(messages) == 2:
                        builder_runs["count"] += 1
                        if builder_runs["count"] == 1:
                            # First attempt writes invalid syntax so Reviewer triggers `revise`!
                            code = "def broken(:\n"
                        else:
                            # Revision #1 writes valid deliverable
                            code = "print('OK')\n"
                        return {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"w_{idx}",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps({"path": "app.py", "content": code}),
                                    },
                                },
                                {
                                    "id": f"r_{idx}",
                                    "type": "function",
                                    "function": {
                                        "name": "run_cmd",
                                        "arguments": json.dumps({"command": "ls -la"}),
                                    },
                                },
                            ],
                        }
                    return {"role": "assistant", "content": "Wrote app.py."}

                return {"role": "assistant", "content": "Done."}

            worker = QwenCodingWorker(ScriptedWorkerBackend(graph_script), harness_dir)
            runner = GraphRunner(worker, SystemOneEngine())
            res = runner.run(
                task="Create a Python script named `app.py` that prints OK.",
                workdir=workdir,
                graph=reloaded,
                expected_files=["app.py"],
                difficulty="medium",
            )
            self.assertTrue(res.ok)
            self.assertEqual(res.status, "pass")
            self.assertEqual(res.revisions_used, 1)
            self.assertNotIn("write_file", node_tool_schemas["researcher"])
            self.assertIn("write_file", node_tool_schemas["builder"])
            roles = [t.role for t in res.traces]
            self.assertEqual(roles, ["researcher", "builder", "reviewer", "builder", "reviewer"])

            # Verify bounded revision cap escalates cleanly when builder stays broken
            workdir2 = tmp_path / "proj_stuck"
            workdir2.mkdir()

            def always_broken(idx: int, messages: list[dict[str, Any]], tool_names: list[str]) -> dict[str, Any]:
                user_msg = messages[1]["content"]
                if "Builder" in user_msg and len(messages) == 2:
                    return {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"b_{idx}",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "app.py", "content": "def broken(:\n"}),
                                },
                            },
                            {
                                "id": f"r_{idx}",
                                "type": "function",
                                "function": {
                                    "name": "run_cmd",
                                    "arguments": json.dumps({"command": "ls"}),
                                },
                            },
                        ],
                    }
                return {"role": "assistant", "content": "Done."}

            stuck_runner = GraphRunner(QwenCodingWorker(ScriptedWorkerBackend(always_broken), harness_dir), SystemOneEngine())
            stuck_res = stuck_runner.run(
                task="Create `app.py`.",
                workdir=workdir2,
                graph="fast_fix",
                expected_files=["app.py"],
                difficulty="easy",
            )
            self.assertFalse(stuck_res.ok)
            self.assertEqual(stuck_res.status, "escalate")
            self.assertEqual(stuck_res.revisions_used, 2)

    def test_sft_dataset_exporter_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "sft.jsonl"
            bdir = Path(__file__).resolve().parent.parent / "benchmarks"
            rep = export_error_state_sft_dataset(bdir, out_jsonl)
            self.assertTrue(out_jsonl.is_file())
            self.assertGreater(rep["total_records"], 0)
            first = json.loads(out_jsonl.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("task", first)
            self.assertIn("state", first)

    def test_gated_consult_frontier_blocks_lazy_turn1_and_unblocks_stuck_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness_dir = tmp_path / "harness"
            workdir = tmp_path / "app"
            workdir.mkdir()
            (workdir / "data.txt").write_text("seed\n", encoding="utf-8")

            consult_hits: list[str] = []
            consultant = CallbackFrontierConsultant(
                lambda req: (
                    consult_hits.append(req.question)
                    or "Use big-endian uint32 struct.unpack('>I', header[:4]) for the WAL checksum."
                ),
                name="antigravity-carbon",
            )

            def worker_script(idx: int, messages: list[dict[str, Any]], tool_names: list[str]) -> dict[str, Any]:
                if idx == 0:
                    # Lazy Turn-1 consult must be BLOCKED before spending any frontier tokens!
                    return {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "lazy_1",
                                "type": "function",
                                "function": {
                                    "name": "consult_frontier",
                                    "arguments": json.dumps(
                                        {
                                            "question": "Solve the whole WAL checksum task for me please.",
                                            "tried_so_far": "nothing yet",
                                        }
                                    ),
                                },
                            },
                            {
                                "id": "read_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": "data.txt"}),
                                },
                            },
                        ],
                    }
                if idx == 1:
                    # Turn 2 after local inspection -> ALLOWED (budget 1/1)
                    return {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "real_2",
                                "type": "function",
                                "function": {
                                    "name": "consult_frontier",
                                    "arguments": json.dumps(
                                        {
                                            "question": "Is SQLite WAL frame checksum big-endian or little-endian?",
                                            "error_or_snippet": "AssertionError: checksum mismatch on frame 2",
                                            "tried_so_far": "Read data.txt and tested little-endian unpack <I.",
                                        }
                                    ),
                                },
                            }
                        ],
                    }
                if idx == 2:
                    # Turn 3 over-budget 2nd consult -> BLOCKED (1/1 already used)
                    return {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "over_3",
                                "type": "function",
                                "function": {
                                    "name": "consult_frontier",
                                    "arguments": json.dumps(
                                        {
                                            "question": "One more question please about formatting.",
                                            "tried_so_far": "tried again",
                                        }
                                    ),
                                },
                            }
                        ],
                    }
                return {"role": "assistant", "content": "Unblocked and completed using big-endian >I."}

            backend = ScriptedWorkerBackend(worker_script)
            worker = QwenCodingWorker(backend, harness_dir)
            chunk = CodingChunk(
                chunk_id="consult-test",
                title="WAL Checksum Fix",
                instruction="Fix WAL checksum.",
                workdir=str(workdir),
                max_turns=6,
                frontier_consultant=consultant,
                max_frontier_consults=1,
                system_one=SystemOneEngine(),
            )
            res = worker.execute_chunk(chunk)
            self.assertTrue(res.ok)
            self.assertIn("consult_frontier", backend.calls[0]["tool_names"])
            self.assertEqual(len(consult_hits), 1)
            self.assertEqual(res.frontier_consults, 1)
            self.assertGreater(res.frontier_prompt_tokens, 0)
            self.assertGreater(res.frontier_completion_tokens, 0)
            self.assertIn("Blocked lazy Turn-1 consult", res.trajectory)
            self.assertIn("FRONTIER ARCHITECT ADVICE (antigravity-carbon", res.trajectory)
            self.assertIn("budget exhausted (1/1 used)", res.trajectory)

            # Verify CarbonFileBridgeConsultant round-trip
            qdir = tmp_path / "consult_queue"
            bridge = CarbonFileBridgeConsultant(qdir, poll_timeout_s=2.0, poll_interval_s=0.05)
            req = make_consult_request(
                chunk_id="bridge-1",
                question="Exact modulus for finite field GF(2^8)?",
                error_or_snippet="poly mismatch",
                tried_so_far="checked 0x11b",
                workdir=str(workdir),
                turn=4,
            )

            def write_carbon_reply() -> None:
                import time as _t

                _t.sleep(0.15)
                (qdir / f"resp_{req.request_id}.json").write_text(
                    json.dumps({"advice": "Use AES polynomial 0x11b.", "prompt_tokens": 42, "completion_tokens": 12}),
                    encoding="utf-8",
                )

            th = threading.Thread(target=write_carbon_reply, daemon=True)
            th.start()
            bresp = bridge.consult(req)
            self.assertTrue(bresp.ok)
            self.assertIn("0x11b", bresp.advice)
            self.assertEqual(bresp.completion_tokens, 12)

    def test_dual_generate_and_fix_high_thinking_quotas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness_dir = tmp_path / "harness"
            workdir = tmp_path / "app"
            workdir.mkdir()

            def phase_script(idx: int, messages: list[dict[str, Any]], tool_names: list[str]) -> dict[str, Any]:
                if idx == 0:
                    return {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "t1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "sol.py", "content": "x = 1\n"}),
                                },
                            }
                        ],
                    }
                if idx == 1:
                    # Failing verification command -> triggers Fix-phase high-thinking unlock!
                    return {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "t2",
                                "type": "function",
                                "function": {
                                    "name": "run_cmd",
                                    "arguments": json.dumps({"command": "python3 -c 'assert False'"}),
                                },
                            }
                        ],
                    }
                if idx == 2:
                    # Fix turn (should receive reasoning_effort="high") -> passes!
                    return {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "t3",
                                "type": "function",
                                "function": {
                                    "name": "run_cmd",
                                    "arguments": json.dumps({"command": "python3 -c 'print(1)'"}),
                                },
                            }
                        ],
                    }
                return {"role": "assistant", "content": "Fixed and verified."}

            backend = ScriptedWorkerBackend(phase_script)
            worker = QwenCodingWorker(backend, harness_dir)
            chunk = CodingChunk(
                chunk_id="dual-quota-test",
                title="Dual Gen/Fix High Thinking",
                instruction="Solve and verify.",
                workdir=str(workdir),
                max_turns=6,
                reasoning_effort="low",
                gen_high_turns=1,
                fix_high_turns=2,
                min_reasoning_effort="low",
            )
            res = worker.execute_chunk(chunk)
            self.assertTrue(res.ok)
            effs = [c["reasoning_effort"] for c in backend.calls]
            # Turn 1: high (gen quota 1/1) -> Turn 2: low (floor, cmd fails) -> Turn 3: high (fix quota 1/2, cmd passes) -> Turn 4: low (floor)
            self.assertEqual(effs, ["high", "low", "high", "low"])
            self.assertEqual(res.gen_high_turns_used, 1)
            self.assertEqual(res.fix_high_turns_used, 1)


if __name__ == "__main__":
    unittest.main()

"""End-to-end verification for FreeHand (Frontier) x Harness² (Qwen4-35B-A3B Coding Worker)."""

from __future__ import annotations

import http.server
import json
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fh2.orchestrator import FreeHandSessionSpec, run_freehand_orchestrator
from fh2.quorum import QuorumStore
from fh2.qwen_worker import CodingChunk, QwenCodingWorker
from fh2.surface import QWEN_CODING_SURFACE
from fh2.tunnel import TunnelConfig, probe_tunnel
from harness2.core import tree as harness_tree


class _RealisticQwenSimBackend:
    """Simulates a 3B-active Qwen4-35B-A3B model that stops prematurely on a subtle bug
    UNLESS a `Stop` verification hook pushes the failing test feedback into its loop."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
    ) -> dict[str, Any]:
        last = messages[-1]
        role = last.get("role")
        content = str(last.get("content") or "")

        # Turn 1: Read target file (also emits <think> block to verify KV-cache stripping)
        if role == "user" and "Chunk `" in content:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<think>Let me inspect discount.py first.</think>",
                            "tool_calls": [
                                {
                                    "id": "call_read_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": json.dumps({"path": "discount.py"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 220, "completion_tokens": 35},
            }

        # Turn 2: After reading file, applies a partial fix (fixes percentage math, misses negative cap)
        if role == "tool" and "def apply_discount" in content:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>Applying percentage fix using XML tool call fallback.</think>\n"
                                '<tool_call>{"name": "edit_file", "arguments": {'
                                '"path": "discount.py", '
                                '"old_text": "return price - pct", '
                                '"new_text": "return round(price * (1 - pct / 100.0), 2)"'
                                "}}</tool_call>"
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 310, "completion_tokens": 55},
            }

        # Turn 3: After first edit succeeds, Qwen4 prematurely tries to stop without running tests!
        if role == "tool" and "OK: updated discount.py" in content and len(messages) < 7:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<think>Looks done.</think>Updated `apply_discount` formula.",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 360, "completion_tokens": 20},
            }

        # Turn 4 (ONLY reached when Harness² v1 `Stop` hook blocks premature stop with test failure!):
        if role == "user" and "Stop hook blocked completion" in content:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<think>Aha! pct > 100 makes price negative. Clamping at 0.0.</think>",
                            "tool_calls": [
                                {
                                    "id": "call_fix_clamp",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "discount.py",
                                                "old_text": "return round(price * (1 - pct / 100.0), 2)",
                                                "new_text": "return max(0.0, round(price * (1 - pct / 100.0), 2))",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 440, "completion_tokens": 48},
            }

        # Final turn after clamped edit succeeds
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Fixed percentage calculation and clamped floor at 0.0; tests pass.",
                    }
                }
            ],
            "usage": {"prompt_tokens": 490, "completion_tokens": 18},
        }


class _LocalMockHTTPServer:
    """Serves both Qwen4 tunnel endpoints AND Frontier FreeHand OpenAI-Chat endpoints locally."""

    def __init__(self, state_dir: Path, repo_dir: Path):
        self.state_dir = state_dir
        self.repo_dir = repo_dir
        self.qwen_sim = _RealisticQwenSimBackend()
        self.freehand_turn = 0
        self._httpd: socketserver.TCPServer | None = None
        self.port = 0

    def __enter__(self) -> _LocalMockHTTPServer:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.endswith("/models"):
                    self._send_json({"object": "list", "data": [{"id": "qwen4-35b-a3b"}]})
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                model = body.get("model", "")

                # Route 1: Colab L4 Qwen4-35B-A3B worker requests
                if "qwen4" in model:
                    resp = parent.qwen_sim.complete(
                        body.get("messages", []),
                        body.get("tools", []),
                        reasoning_effort=body.get("reasoning_effort", "low"),
                    )
                    self._send_json(resp)
                    return

                # Route 2: Frontier Gemini Carbon running inside Microsoft FreeHand `agent.py`
                parent.freehand_turn += 1
                if parent.freehand_turn == 1:
                    cmd = (
                        f"{sys.executable} -m fh2 --state-dir {parent.state_dir} dispatch "
                        f"--chunk-id chunk-discount-1 "
                        f"--title 'Fix discount clamping' "
                        f"--workdir {parent.repo_dir} "
                        f"--files discount.py "
                        f"--verify \"{sys.executable} test_discount.py\" "
                        f"--instruction 'Fix percentage discount and clamp negative prices to 0.0'"
                    )
                    msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "fh_bash_1",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": json.dumps({"command": cmd, "timeout_s": 60}),
                                },
                            }
                        ],
                    }
                else:
                    msg = {
                        "role": "assistant",
                        "content": "Delegated chunk-discount-1 to Qwen4-35B-A3B on Evolved Harness² v1; all tests passed.",
                    }

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunk_event = {
                        "id": f"chatcmpl-{parent.freehand_turn}",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": msg,
                                "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 300, "completion_tokens": 45, "total_tokens": 345},
                    }
                    self.wfile.write(f"data: {json.dumps(chunk_event)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self._send_json(
                        {
                            "id": f"chatcmpl-{parent.freehand_turn}",
                            "object": "chat.completion",
                            "model": model,
                            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 300, "completion_tokens": 45, "total_tokens": 345},
                        }
                    )

        class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True

        self._httpd = ThreadedTCPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()


class DualHarnessEndToEndTests(unittest.TestCase):
    def _seed_buggy_repo(self, repo_dir: Path) -> None:
        repo_dir.mkdir(parents=True, exist_ok=True)
        (repo_dir / "discount.py").write_text(
            "def apply_discount(price: float, pct: float) -> float:\n"
            "    return price - pct\n",
            encoding="utf-8",
        )
        (repo_dir / "test_discount.py").write_text(
            "from discount import apply_discount\n\n"
            "assert apply_discount(200.0, 15.0) == 170.0\n"
            "assert apply_discount(50.0, 150.0) == 0.0, 'Price must not go negative'\n"
            "print('ALL_DISCOUNT_TESTS_PASSED')\n",
            encoding="utf-8",
        )

    def test_01_colab_launcher_and_notebook_valid(self) -> None:
        script = ROOT / "colab" / "launch_qwen4_l4.sh"
        nb_path = ROOT / "colab" / "Qwen4_35B_A3B_L4_Tunnel.ipynb"
        self.assertTrue(script.is_file())
        self.assertTrue(nb_path.is_file())

        proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        script_text = script.read_text(encoding="utf-8")
        self.assertIn("--lazy-mode auto", script_text)
        self.assertIn("bartowski/Qwen4-35B-A3B-GGUF", script_text)
        self.assertIn("trycloudflare", script_text)

        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["metadata"]["colab"]["gpuType"], "L4")
        self.assertTrue(nb["metadata"]["colab"]["high_ram"])

    def test_02_quorum_4th_vote_evolves_harness2_and_freehand_orchestrates(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="fh2-e2e-"))
        try:
            state_dir = tmp / ".fh2"
            repo_dir = tmp / "repo"
            self._seed_buggy_repo(repo_dir)

            store = QuorumStore(state_dir)
            self.assertEqual(store.current_version(), 0)

            with _LocalMockHTTPServer(state_dir, repo_dir) as srv:
                api_base = f"http://127.0.0.1:{srv.port}/v1"
                probe = probe_tunnel(api_base, "fh2-testkey", "qwen4-35b-a3b", smoke_chat=True)
                self.assertTrue(probe["ok"])
                tcfg = TunnelConfig(api_base=api_base, api_key="fh2-testkey", model="qwen4-35b-a3b")
                tcfg.save(state_dir)

                # Archive the clean buggy workspace and run on v0 harness -> FAILS verification!
                # (Because v0 has no `Stop` verification hook, so Qwen4 stops prematurely after partial fix)
                chunk = CodingChunk(
                    chunk_id="chunk-discount-0",
                    title="Fix apply_discount()",
                    instruction="Fix percentage calculation and clamp negative results to 0.0.",
                    workdir=str(repo_dir),
                    target_files=["discount.py"],
                    verify_cmd=f"{sys.executable} test_discount.py",
                )
                store.archive_chunk(chunk, repo_dir)

                worker_v0 = QwenCodingWorker(srv.qwen_sim, store.active_harness_dir)
                res_v0 = worker_v0.execute_chunk(chunk)
                self.assertFalse(res_v0.ok, "Baseline v0 harness should fail when Qwen stops early")
                self.assertGreater(res_v0.think_chars, 0)

                # Reset repo back to initial buggy state before FreeHand + evolved harness run
                self._seed_buggy_repo(repo_dir)

                # Cast Votes 1, 2, 3 (with slight slug variations to test semantic bucketing!)
                v1 = store.cast_vote(
                    component="hooks",
                    feature="enforce_verify_on_stop",
                    proposal="Run FH2_VERIFY_CMD inside Stop hook so Qwen4 cannot finish with failing tests",
                    chunk_id="chunk-discount-0",
                    worker_backend=srv.qwen_sim,
                )
                v2 = store.cast_vote(
                    component="plugins",  # alias for hooks.json (c8)
                    feature="stop-verify-enforce",
                    proposal="Block agent stop until FH2_VERIFY_CMD exits 0",
                    chunk_id="chunk-discount-0",
                    worker_backend=srv.qwen_sim,
                )
                v3 = store.cast_vote(
                    component="hooks",
                    feature="enforce_stop_verify",
                    proposal="Require test command pass in Stop middleware hook",
                    chunk_id="chunk-discount-0",
                    worker_backend=srv.qwen_sim,
                )
                self.assertEqual(v1.bucket_key, v2.bucket_key)
                self.assertEqual(v2.bucket_key, v3.bucket_key)
                self.assertEqual(v3.vote_count, 3)
                self.assertFalse(v3.triggered_evolution, "3 votes must NOT trigger (>3 required)")
                self.assertEqual(store.current_version(), 0)

                # Vote 4 (> 3!) -> Triggers genuine Google Harness² Propose-Probe-Compose!
                v4 = store.cast_vote(
                    component="hooks",
                    feature="enforce_verify_on_stop",
                    proposal="Add Stop command hook executing FH2_VERIFY_CMD before accepting completion",
                    chunk_id="chunk-discount-0",
                    worker_backend=srv.qwen_sim,
                )
                self.assertEqual(v4.vote_count, 4)
                self.assertTrue(v4.triggered_evolution)
                self.assertTrue(v4.merged, v4.message)
                self.assertEqual(v4.new_version, 1)
                self.assertEqual(v4.probe_summary["base_passes"], 0)
                self.assertEqual(v4.probe_summary["candidate_passes"], 1)

                # Confirm Harness² persistent Experience Library recorded EXPERIENCE.md + INDEX.md
                exp_files = list((state_dir / "harness2_library").rglob("EXPERIENCE.md"))
                self.assertEqual(len(exp_files), 1)
                evolved_tree = harness_tree.read_tree(QWEN_CODING_SURFACE, store.active_harness_dir)
                self.assertIn("Stop", json.loads(evolved_tree["hooks.json"])["hooks"])

                # Now launch the REAL Microsoft FreeHand runtime (`agent.py`) as the single Frontier Orchestrator!
                # It calls `bash` -> `python3 -m fh2 dispatch ...` -> Qwen4 runs on Evolved Harness² v1 -> PASSES!
                import os

                old_key = os.environ.get("GEMINI_API_KEY")
                os.environ["GEMINI_API_KEY"] = "mock-carbon-key"
                try:
                    spec = FreeHandSessionSpec(
                        task="Fix apply_discount in discount.py so all tests in test_discount.py pass.",
                        workdir=repo_dir,
                        state_dir=state_dir,
                        preset="gemini",
                        model="gemini-4-carbon",
                        api_base=api_base,
                        max_turns=5,
                    )
                    exit_code, session_dir = run_freehand_orchestrator(spec)
                finally:
                    if old_key is None:
                        os.environ.pop("GEMINI_API_KEY", None)
                    else:
                        os.environ["GEMINI_API_KEY"] = old_key

                self.assertEqual(exit_code, 0)
                self.assertTrue((session_dir / "transcript.json").is_file())

                # Verify the repo's tests now genuinely pass!
                check = subprocess.run(
                    [sys.executable, "test_discount.py"],
                    cwd=str(repo_dir),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(check.returncode, 0, check.stderr)
                self.assertIn("ALL_DISCOUNT_TESTS_PASSED", check.stdout)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

"""End-to-end unit & integration tests for `fh2` v1.0 standalone CLI and `fh2 ui` Web Studio."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from fh2 import BUNDLED_VENDOR, __version__
from fh2.cli import main as cli_main
from fh2.config import StudioConfig, mask_secret
from fh2.web.server import create_ui_server


class _DeterministicStudioWorkerBackend:
    """Deterministic local worker backend that edits `app.py` and passes verification."""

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
        last_role = messages[-1].get("role")
        if last_role == "user":
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "app.py",
                                                "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 35},
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Implemented `add(a, b)` in `app.py` and verified.",
                    }
                }
            ],
            "usage": {"prompt_tokens": 150, "completion_tokens": 18},
        }


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    hdrs = {"Accept": "application/json", **(headers or {})}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_bundled_harness2_and_version() -> None:
    assert __version__ == "1.2.0"
    assert (BUNDLED_VENDOR / "harness2" / "core" / "tree.py").is_file()
    assert (BUNDLED_VENDOR / "harness2" / "LICENSE").is_file()


def test_studio_config_masking_and_permissions(tmp_path: Path) -> None:
    state_dir = tmp_path / ".fh2"
    cfg = StudioConfig(
        frontier_provider="openai",
        frontier_api_key="sk-secret-1234567890abcdef",
        qwen_api_base="http://127.0.0.1:18080/v1",
        qwen_api_key="fh2-token-987654321",
    )
    saved = cfg.save(state_dir)
    assert saved.is_file()
    mode = stat.S_IMODE(os.stat(saved).st_mode)
    assert mode == 0o600

    pub = StudioConfig.load(state_dir).to_public_dict()
    dumped = json.dumps(pub)
    assert "sk-secret-1234567890abcdef" not in dumped
    assert "fh2-token-987654321" not in dumped
    assert pub["has_frontier_api_key"] is True
    assert pub["frontier_api_key_masked"] == mask_secret("sk-secret-1234567890abcdef")


def test_cli_doctor_json(tmp_path: Path, capsys: Any) -> None:
    state_dir = tmp_path / ".fh2"
    rc = cli_main(["--state-dir", str(state_dir), "doctor", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["fh2_version"] == "1.2.0"
    assert out["harness2"]["bundled_core"] is True
    assert out["harness2"]["active_version"] == "v0"


def test_skill_installer_all_platforms_and_plugin_manifests(tmp_path: Path, monkeypatch: Any) -> None:
    from fh2 import PACKAGE_ROOT
    from fh2.skill_installer import install_skills

    fake_home = tmp_path / "home"
    for d in (
        fake_home / ".gemini" / "config",
        fake_home / ".agents",
        fake_home / ".claude",
        fake_home / ".codex",
    ):
        d.mkdir(parents=True)
    monkeypatch.setenv("CODEX_HOME", str(fake_home / ".codex"))

    ws = tmp_path / "workspace"
    ws.mkdir()

    rep = install_skills(
        "auto",
        home_dir=fake_home,
        workspace_dir=ws,
        write_workspace_mcp=True,
    )
    assert rep["ok"] is True
    platforms = {item["platform"]: Path(item["path"]) for item in rep["installed"]}
    assert set(platforms) == {"antigravity-skill", "universal-agents", "claude-code", "codex"}
    for dst in platforms.values():
        assert (dst / "SKILL.md").is_file()
        assert (dst / "agents" / "openai.yaml").is_file()
        assert (dst / "references" / "setup-and-mcp.md").is_file()
        assert (dst / "assets" / "logo.svg").is_file()

    mcp_cfg = json.loads((ws / ".mcp.json").read_text(encoding="utf-8"))
    assert mcp_cfg["mcpServers"]["freehand-harness2"]["args"] == ["mcp"]

    # Antigravity plugin bundle target
    plug_rep = install_skills("antigravity-plugin", home_dir=fake_home)
    plug_dir = Path(plug_rep["installed"][0]["path"])
    manifest = json.loads((plug_dir / "plugin.json").read_text(encoding="utf-8"))
    allowed_keys = {
        "name",
        "displayName",
        "version",
        "description",
        "logo",
        "suggestedPrompts",
        "author",
        "homepage",
        "repository",
        "disabled",
    }
    assert set(manifest) <= allowed_keys
    assert (plug_dir / "skills" / "freehand-harness2" / "SKILL.md").is_file()
    assert (plug_dir / "assets" / "logo.svg").is_file()

    # Repo-root publishing manifests (Antigravity + Claude Code + Codex)
    assert (PACKAGE_ROOT / "plugin.json").is_file()
    assert (PACKAGE_ROOT / ".claude-plugin" / "plugin.json").is_file()
    assert (PACKAGE_ROOT / ".claude-plugin" / "marketplace.json").is_file()
    openai_yaml = (PACKAGE_ROOT / "skills" / "freehand-harness2" / "agents" / "openai.yaml").read_text(
        encoding="utf-8"
    )
    assert "$freehand-harness2" in openai_yaml


def test_mcp_server_and_compact_dispatch(tmp_path: Path) -> None:
    import io

    from fh2.mcp_server import FH2MCPServer, _read_mcp_frame, _write_mcp_frame

    state_dir = tmp_path / ".fh2"
    repo_dir = tmp_path / "mcp_repo"
    repo_dir.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_dir), check=True)
    (repo_dir / "app.py").write_text("def add(a: int, b: int) -> int:\n    return 0\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=str(repo_dir), check=True)

    srv = FH2MCPServer(
        state_dir=state_dir,
        worker_backend=_DeterministicStudioWorkerBackend(),
    )

    init_resp = srv.handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
    )
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "freehand-harness2"

    # Notifications return None
    assert srv.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert tool_names == {"fh2_doctor", "fh2_connect", "fh2_dispatch", "fh2_vote", "fh2_witness"}

    call_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "fh2_dispatch",
                "arguments": {
                    "title": "Implement add(a, b)",
                    "instruction": "Implement add(a, b) in app.py returning a + b",
                    "workdir": str(repo_dir),
                    "target_files": ["app.py"],
                    "verify_cmd": "python3 -c 'import app; assert app.add(4, 5) == 9'",
                },
            },
        }
    )
    assert call_resp is not None
    assert call_resp["result"]["isError"] is False
    raw_txt = call_resp["result"]["content"][0]["text"]
    assert len(raw_txt) < 1800  # compact ~250-token digest!
    digest = json.loads(raw_txt)
    assert digest["ok"] is True
    assert digest["verified"] is True
    assert "app.py" in digest["modified_files"]
    assert "app.py" in digest["git_diff_stat"]
    assert Path(digest["trajectory_file"]).is_file()

    # Verify both newline and Content-Length wire framing round-trip cleanly
    for mode in ("newline", "framed"):
        buf = io.BytesIO()
        _write_mcp_frame(buf, {"jsonrpc": "2.0", "id": 9, "method": "ping"}, mode)
        buf.seek(0)
        parsed, detected_mode = _read_mcp_frame(buf)
        assert detected_mode == mode
        assert parsed == {"jsonrpc": "2.0", "id": 9, "method": "ping"}


def test_web_studio_static_security_quorum_and_live_sse(tmp_path: Path) -> None:
    state_dir = tmp_path / ".fh2"
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_dir), check=True)
    (repo_dir / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=str(repo_dir), check=True)

    httpd = create_ui_server(
        state_dir=state_dir,
        host="127.0.0.1",
        port=0,
        default_workdir=repo_dir,
        worker_backend_factory=lambda _cfg: _DeterministicStudioWorkerBackend(),
    )
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        # 1. Static UI assets load cleanly with modern web patterns
        for rel, needle in (
            ("/", 'closedby="any"'),
            ("/static/styles.css", "light-dark("),
            ("/static/app.js", "EventSource"),
        ):
            with opener.open(f"{base}{rel}", timeout=5.0) as resp:
                assert resp.status == 200
                text = resp.read().decode("utf-8")
                assert needle in text

        # 2. Security: block cross-origin POST (CSRF) & hostile Host header (DNS rebinding)
        code_csrf, body_csrf = _http_json(
            f"{base}/api/config",
            method="POST",
            payload={"frontier_provider": "solo"},
            headers={"Origin": "https://evil.attacker.invalid"},
        )
        assert code_csrf == 403
        assert body_csrf["ok"] is False

        code_host, _ = _http_json(
            f"{base}/api/status",
            headers={"Host": "evil.rebind.invalid"},
        )
        assert code_host == 403

        # 3. Save config with secret key and verify `/api/status` masks it
        code_cfg, body_cfg = _http_json(
            f"{base}/api/config",
            method="POST",
            payload={
                "frontier_provider": "solo",
                "frontier_api_key": "sk-never-leak-this-secret-token",
                "default_workdir": str(repo_dir),
            },
            headers={"Origin": base},
        )
        assert code_cfg == 200
        assert "sk-never-leak-this-secret-token" not in json.dumps(body_cfg)

        code_st, body_st = _http_json(f"{base}/api/status")
        assert code_st == 200
        assert "sk-never-leak-this-secret-token" not in json.dumps(body_st)
        assert body_st["benchmarks"]["headline"]["swebench_verified_100"]["resolved_raw"] == 71

        # 4. Launch a Solo Qwen4 coding task via POST /api/runs and consume live SSE stream
        code_run, body_run = _http_json(
            f"{base}/api/runs",
            method="POST",
            payload={
                "task": "Fix add(a, b) in app.py so it returns a + b",
                "workdir": str(repo_dir),
                "provider": "solo",
                "verify_cmd": "python3 -c 'import app; assert app.add(2, 3) == 5'",
            },
            headers={"Origin": base},
        )
        assert code_run == 201
        run_id = body_run["run"]["run_id"]

        sse_events: list[dict[str, Any]] = []
        end_summary: dict[str, Any] | None = None
        with opener.open(f"{base}/api/runs/{run_id}/events", timeout=15.0) as sse_resp:
            assert "text/event-stream" in (sse_resp.headers.get("Content-Type") or "")
            current_event = "message"
            for raw in sse_resp:
                line = raw.decode("utf-8").strip()
                if not line:
                    current_event = "message"
                    continue
                if line.startswith("event:"):
                    current_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line[5:].strip())
                    if current_event == "end":
                        end_summary = payload
                        break
                    sse_events.append(payload)

        assert end_summary is not None
        assert end_summary["status"] == "succeeded"
        assert end_summary["meter"]["frontier_tokens_saved_pct"] == 100.0
        ev_types = {e["type"] for e in sse_events}
        assert {"session_start", "worker_start", "worker_tool", "worker_verify", "session_done"} <= ev_types

        # 5. Live git diff endpoint shows exact `+    return a + b` modification
        code_diff, body_diff = _http_json(f"{base}/api/runs/{run_id}/diff")
        assert code_diff == 200
        assert body_diff["is_git"] is True
        assert "+    return a + b" in body_diff["diff"]

        # 6. Cast 4 Quorum votes via `/api/vote` and confirm active Harness² promotes v0 -> v1!
        for idx in range(1, 5):
            code_v, body_v = _http_json(
                f"{base}/api/vote",
                method="POST",
                payload={
                    "component": "guardrails",
                    "feature": "verify_clean_git_status_before_stop",
                    "proposal": f"Check git status before stopping (evidence #{idx}).",
                    "offline_probe": True,
                },
                headers={"Origin": base},
            )
            assert code_v == 200
            if idx < 4:
                assert body_v["outcome"]["merged"] is False
            else:
                assert body_v["outcome"]["triggered_evolution"] is True
                assert body_v["outcome"]["merged"] is True
                assert body_v["outcome"]["new_version"] == 1

        code_h2, body_h2 = _http_json(f"{base}/api/harness")
        assert code_h2 == 200
        assert body_h2["version"] == "v1"
        assert "[Quorum:verify_clean_git_status_before_stop]" in body_h2["files"]["guardrails.md"]
    finally:
        httpd.shutdown()
        httpd.server_close()

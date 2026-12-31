#!/usr/bin/env python3
"""All-in-One Mac Terminal Launcher for Colab GPU + Qwen4-35B-A3B + Cloudflare Tunnel.

Eliminates:
  1. Colab's ~15-min unconnected VM reaper (`Session appears to be lost (404/401)`) by
     provisioning, uploading, executing, and maintaining a keep-alive heartbeat in ONE run.
  2. PyPI `jupyter-kernel-client` missing `suppress_origin=True` & `colab-runtime-proxy-token`
     on WebSocket upgrades.
  3. Manual URL copy-pasting: automatically downloads `/content/qwen4_l4/tunnel_info.json`
     and registers `.fh2/tunnel.json` for `freehand-harness2`.

Run from your Mac Terminal:
  ~/.local/share/uv/tools/google-colab-cli/bin/python \
    /Users/satyapalsharma/.gemini/antigravity/scratch/freehand-harness2/colab/one_click_mac_launch.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from colab_cli.common import state
from colab_cli.runtime import ColabRuntime
from jupyter_kernel_client.wsclient import KernelWebSocketClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COLAB_BIN = Path.home() / ".local" / "bin" / "colab"
LAUNCH_SCRIPT = PROJECT_ROOT / "colab" / "launch_qwen4_l4.sh"
STATE_DIR = PROJECT_ROOT / ".fh2"


def _patch_wsclient_in_memory(proxy_token: str) -> None:
    """Fix PyPI jupyter-kernel-client WebSocket handshake for Colab Runtime Proxy (in-memory only)."""
    def _patched_run_websocket(self: KernelWebSocketClient) -> None:
        if self.kernel_socket is None:
            return
        if "colab-runtime-proxy-token=" not in self.kernel_socket.url:
            sep = "&" if "?" in self.kernel_socket.url else "?"
            self.kernel_socket.url += f"{sep}colab-runtime-proxy-token={proxy_token}"
        self.kernel_socket.run_forever(
            ping_interval=self.ping_interval,
            reconnect=self.reconnect_interval,
            suppress_origin=True,
        )

    KernelWebSocketClient._run_websocket = _patched_run_websocket  # type: ignore[method-assign]


def _run_cli(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [str(COLAB_BIN), *args]
    print(f"[mac-launcher] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, text=True, check=check)


def _stream_output(output: dict) -> None:
    otype = output.get("output_type")
    if otype == "stream":
        target = sys.stderr if output.get("name") == "stderr" else sys.stdout
        target.write(output.get("text", ""))
        target.flush()
    elif otype in ("execute_result", "display_data"):
        txt = (output.get("data") or {}).get("text/plain", "")
        if txt:
            print(txt, flush=True)
    elif otype == "error":
        sys.stderr.write("\n".join(output.get("traceback", [])) + "\n")
        sys.stderr.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", "-s", default="qwen4-l4")
    ap.add_argument("--gpu", default="T4", choices=("L4", "T4", "A100", "G4", "H100"))
    ap.add_argument("--no-high-mem", action="store_true")
    ap.add_argument("--no-keepalive", action="store_true", help="Exit after tunnel connects")
    args = ap.parse_args()

    # 1. Clean stale sessions and allocate fresh Colab GPU VM right now (zero idle gap!)
    _run_cli(["sessions"], check=False)
    existing = state.store.get(args.session)
    if existing is None:
        new_args = ["new", "-s", args.session, "--gpu", args.gpu]
        if not args.no_high_mem and args.gpu != "L4":
            new_args.append("--high-mem")
        res = _run_cli(new_args, check=False)
        if res.returncode != 0 and args.gpu == "L4":
            print("[mac-launcher] L4 unavailable (503); falling back to T4 + High-RAM...", flush=True)
            _run_cli(["new", "-s", args.session, "--gpu", "T4", "--high-mem"], check=True)
        elif res.returncode != 0:
            return res.returncode
    else:
        print(f"[mac-launcher] Reusing active session '{args.session}'.", flush=True)

    # 2. Upload launch_qwen4_l4.sh immediately
    _run_cli(["upload", "-s", args.session, str(LAUNCH_SCRIPT), "/content/launch_qwen4_l4.sh"])

    # 3. Execute launch_qwen4_l4.sh over ColabRuntime with suppress_origin=True
    s = state.get_session(args.session)
    _patch_wsclient_in_memory(s.token)

    def _on_kid(kid: str) -> None:
        s.kernel_id = kid
        state.store.add(s)

    def _on_sid(sid: str) -> None:
        s.session_id = sid
        state.store.add(s)

    print("[mac-launcher] Attaching to Colab kernel & running /content/launch_qwen4_l4.sh ...", flush=True)
    rt = ColabRuntime(
        s.url,
        s.token,
        session_name=args.session,
        kernel_id=s.kernel_id,
        session_id=s.session_id,
        on_kernel_started=_on_kid,
        on_session_started=_on_sid,
    )

    remote_py = (
        "import subprocess, sys\n"
        "p = subprocess.Popen(['bash', '/content/launch_qwen4_l4.sh'], "
        "stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "for line in p.stdout:\n"
        "    sys.stdout.write(line)\n"
        "    sys.stdout.flush()\n"
        "rc = p.wait()\n"
        "if rc != 0:\n"
        "    raise RuntimeError(f'launch_qwen4_l4.sh exited with code {rc}')\n"
    )
    outputs = rt.execute_code(remote_py, output_hook=_stream_output, timeout=0)
    if any(o.get("output_type") == "error" for o in (outputs or [])):
        print("[mac-launcher] Remote launch_qwen4_l4.sh reported an error; aborting download.", file=sys.stderr)
        return 1

    # 4. Download /content/qwen4_l4/tunnel_info.json & auto-configure local `.fh2/tunnel.json`
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    remote_info_local = STATE_DIR / "colab_tunnel_info.json"
    _run_cli(
        ["download", "-s", args.session, "/content/qwen4_l4/tunnel_info.json", str(remote_info_local)]
    )
    tinfo = json.loads(remote_info_local.read_text(encoding="utf-8"))

    print("\n[mac-launcher] Auto-connecting local FreeHand x Harness² (`fh2`) to tunnel...", flush=True)
    for conn_attempt in range(1, 8):
        conn_res = subprocess.run(
            [
                sys.executable,
                "-m",
                "fh2",
                "--state-dir",
                str(STATE_DIR),
                "connect",
                "--api-base",
                tinfo["api_base"],
                "--api-key",
                tinfo["api_key"],
                "--model",
                tinfo.get("model", "qwen4-35b-a3b"),
            ],
            cwd=str(PROJECT_ROOT),
            env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
            check=False,
        )
        if conn_res.returncode == 0:
            break
        if conn_attempt < 7:
            print(
                f"[mac-launcher] Tunnel DNS/TLS not ready yet (attempt {conn_attempt}/7); retrying in 5s...",
                flush=True,
            )
            time.sleep(5)
    else:
        raise RuntimeError("Failed to connect fh2 to Colab tunnel after 7 attempts")

    print("\n[mac-launcher] Running on-VM CUDA TPS benchmark...", flush=True)
    bench_py = (
        "import json, time, urllib.request, subprocess\n"
        "info = json.load(open('/content/qwen4_l4/tunnel_info.json'))\n"
        "print('[GPU VRAM Check]', subprocess.check_output("
        "['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu', '--format=csv,noheader'], text=True).strip())\n"
        "req = urllib.request.Request(\n"
        "    'http://127.0.0.1:18080/v1/chat/completions',\n"
        "    data=json.dumps({\n"
        "        'model': info['model'],\n"
        "        'messages': [{'role': 'user', 'content': 'Write a clean Python function merge_intervals(intervals: list[list[int]]) -> list[list[int]] with docstring and 3 inline doctests. Code only.'}],\n"
        "        'max_tokens': 180,\n"
        "        'temperature': 0.1,\n"
        "        'reasoning_effort': 'low',\n"
        "    }).encode(),\n"
        "    headers={'Content-Type': 'application/json', 'Authorization': f\"Bearer {info['api_key']}\"},\n"
        ")\n"
        "t0 = time.time()\n"
        "resp = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())\n"
        "dt = time.time() - t0\n"
        "timings = resp.get('timings') or {}\n"
        "pp_tps = timings.get('prompt_per_second', 0.0)\n"
        "tg_tps = timings.get('predicted_per_second') or (resp.get('usage', {}).get('completion_tokens', 0) / max(dt, 0.01))\n"
        "print(f'[TPS BENCHMARK] Prefill: {pp_tps:.1f} tok/s | Generation: {tg_tps:.1f} tok/s | Total wall: {dt:.2f}s')\n"
    )
    rt.execute_code(bench_py, output_hook=_stream_output, timeout=0)

    print("\n==================================================================", flush=True)
    print(" READY! .fh2/tunnel.json is saved and verified!", flush=True)
    print(" Go back to Antigravity chat and reply: 'done'", flush=True)
    print(" Keep this terminal open so Colab does not idle-timeout the GPU VM.", flush=True)
    print(" (Press Ctrl+C when completely finished, then run `colab stop -s qwen4-l4`.)", flush=True)
    print("==================================================================", flush=True)

    if args.no_keepalive:
        return 0

    # 5. Keep-alive loop every 45s so Colab never reaps the VM while Antigravity dispatches chunks
    try:
        while True:
            time.sleep(45)
            rt.execute_code(
                "import urllib.request; "
                "print('[keepalive] local server:', urllib.request.urlopen('http://127.0.0.1:18080/health', timeout=5).status)",
                output_hook=_stream_output,
                timeout=30,
            )
    except KeyboardInterrupt:
        print("\n[mac-launcher] Keep-alive stopped. Run `colab stop -s qwen4-l4` to release the VM.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

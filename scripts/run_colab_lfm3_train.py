#!/usr/bin/env python3
"""Train LiquidAI/LFM3-1.7B System-1 LoRA (`v2`: 809 records across TB + SWE-bench + Drift Watchdog)
on a Colab T4 GPU, convert merged HF -> Q4_K_M GGUF, download to `.fh2/lfm3_fh2_q4km.gguf`, and
cleanly stop the Colab training VM when `--stop-after` is set.

Run with colab-cli's Python:
  ~/.local/share/uv/tools/google-colab-cli/bin/python scripts/run_colab_lfm3_train.py \
    --dataset .fh2/system1_sft_dataset_v2.jsonl \
    --report-out .fh2/lfm3_train_report_v2.json \
    --provision-t4 --no-restart-qwen --stop-after
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from colab_cli.common import state
from colab_cli.runtime import ColabRuntime
from jupyter_kernel_client.wsclient import KernelWebSocketClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COLAB_BIN = Path.home() / ".local" / "bin" / "colab"
STATE_DIR = PROJECT_ROOT / ".fh2"


def _patch_ws(proxy_token: str) -> None:
    def _patched(self: KernelWebSocketClient) -> None:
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

    KernelWebSocketClient._run_websocket = _patched  # type: ignore[method-assign]


def _stream(output: dict) -> None:
    ot = output.get("output_type")
    if ot == "stream":
        tgt = sys.stderr if output.get("name") == "stderr" else sys.stdout
        tgt.write(output.get("text", ""))
        tgt.flush()
    elif ot in ("execute_result", "display_data"):
        txt = (output.get("data") or {}).get("text/plain", "")
        if txt:
            print(txt, flush=True)
    elif ot == "error":
        sys.stderr.write("\n".join(output.get("traceback", [])) + "\n")
        sys.stderr.flush()


def _cli(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [str(COLAB_BIN), *args]
    print(f"[lfm3-train] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, text=True, check=check)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="lfm3-train")
    ap.add_argument("--dataset", default=str(STATE_DIR / "system1_sft_dataset_v2.jsonl"))
    ap.add_argument("--report-out", default=str(STATE_DIR / "lfm3_train_report_v2.json"))
    ap.add_argument("--gguf-out", default=str(STATE_DIR / "lfm3_fh2_q4km.gguf"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", default="2e-4")
    ap.add_argument("--provision-t4", action="store_true")
    ap.add_argument("--no-restart-qwen", action="store_true")
    ap.add_argument("--stop-after", action="store_true")
    args = ap.parse_args()

    session = args.session
    sft_local = Path(args.dataset).resolve()
    trainer_local = PROJECT_ROOT / "scripts" / "train_lfm3_system1_lora.py"
    assert sft_local.is_file(), f"Missing {sft_local}"
    assert trainer_local.is_file(), f"Missing {trainer_local}"

    # 0. Optionally provision a fresh Colab T4 session if not active
    if args.provision_t4:
        existing = subprocess.run([str(COLAB_BIN), "sessions"], capture_output=True, text=True, check=False)
        if f"[{session}]" not in (existing.stdout or ""):
            _cli(["new", "-s", session, "--gpu", "T4"])
            time.sleep(3)

    try:
        # 1. Upload dataset + trainer
        _cli(["upload", "-s", session, str(sft_local), "/content/system1_sft_dataset.jsonl"])
        _cli(["upload", "-s", session, str(trainer_local), "/content/train_lfm3_system1_lora.py"])

        s = state.get_session(session)
        _patch_ws(s.token)
        rt = ColabRuntime(s.url, s.token, session_name=session, kernel_id=s.kernel_id, session_id=s.session_id)

        # 2. Train LoRA + convert merged HF -> F16 GGUF -> Q4_K_M GGUF
        remote_bash = rf"""
set -euo pipefail
echo "[STEP 1] Checking GPU..."
pkill -f "llama-server" || true
sleep 2
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv,noheader

echo "[STEP 2] Installing peft + accelerate + gguf + sentencepiece..."
pip uninstall -y kernels || true
pip install -q peft accelerate gguf sentencepiece protobuf

echo "[STEP 3] Training LFM3-1.7B System-1 v2 LoRA ({args.epochs} epochs, r={args.rank}, lr={args.lr})..."
python3 -u /content/train_lfm3_system1_lora.py \
  --dataset /content/system1_sft_dataset.jsonl \
  --model LiquidAI/LFM3-1.7B \
  --out-dir /content/lfm3_system1_lora \
  --epochs {args.epochs} \
  --lr {args.lr} \
  --rank {args.rank} \
  --max-len 1024

echo "[STEP 4] Converting merged LFM3-1.7B v2 HF -> F16 GGUF -> Q4_K_M..."
if [[ ! -d /content/llama_cpp_conv ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama_cpp_conv
fi

# Fetch prebuilt llama-quantize from latest llama.cpp Ubuntu x64 release
mkdir -p /content/llama_bins
if [[ ! -x /content/llama_bins/llama-quantize ]]; then
  python3 - /content/llama_bins <<'PY'
import json, os, sys, tarfile, urllib.request
dest = sys.argv[1]
req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8",
    headers={{"User-Agent": "fh2-lfm3-v2-train"}},
)
releases = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
chosen = None
for rel in releases:
    for a in rel.get("assets", []):
        name = a["name"]
        if "ubuntu-x64" in name and name.endswith(".tar.gz") and "cuda" not in name and "vulkan" not in name and "rocm" not in name:
            chosen = a["browser_download_url"]
            break
    if chosen:
        break
assert chosen, "No ubuntu-x64 llama.cpp release tarball found!"
print("Downloading prebuilt llama.cpp binaries:", chosen, flush=True)
tgz = os.path.join(dest, "llama.tar.gz")
urllib.request.urlretrieve(chosen, tgz)
with tarfile.open(tgz, "r:gz") as tf:
    tf.extractall(dest)
os.remove(tgz)
PY
fi

QUANT_BIN="$(find /content/llama_bins -name llama-quantize -type f -perm -111 | head -n 1)"
QUANT_DIR="$(dirname "$QUANT_BIN")"
export LD_LIBRARY_PATH="${{QUANT_DIR}}:${{LD_LIBRARY_PATH:-}}"

python3 /content/llama_cpp_conv/convert_hf_to_gguf.py \
  /content/lfm3_system1_lora/merged_hf \
  --outfile /content/lfm3_system1_lora/lfm3_fh2_f16.gguf \
  --outtype f16

"$QUANT_BIN" /content/lfm3_system1_lora/lfm3_fh2_f16.gguf /content/lfm3_system1_lora/lfm3_fh2_q4km.gguf Q4_K_M
rm -f /content/lfm3_system1_lora/lfm3_fh2_f16.gguf
echo '{{"type": "merged", "path": "/content/lfm3_system1_lora/lfm3_fh2_q4km.gguf"}}' > /content/lfm3_system1_lora/export_artifact.json
ls -lh /content/lfm3_system1_lora/lfm3_fh2_q4km.gguf
"""
        remote_py = (
            "import subprocess, sys\n"
            f"script = {remote_bash!r}\n"
            "open('/content/run_lfm3_train.sh', 'w').write(script)\n"
            "p = subprocess.Popen(['bash', '/content/run_lfm3_train.sh'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1)\n"
            "for line in p.stdout:\n"
            "    sys.stdout.write(line)\n"
            "    sys.stdout.flush()\n"
            "rc = p.wait()\n"
            "if rc != 0:\n"
            "    raise RuntimeError(f'Training script exited with code {rc}')\n"
        )
        outputs = rt.execute_code(remote_py, output_hook=_stream, timeout=0)
        if any(o.get("output_type") == "error" for o in (outputs or [])):
            print("[lfm3-train] Remote training failed.", file=sys.stderr)
            return 1

        # 3. Backup existing v1 GGUF before downloading v2
        local_gguf = Path(args.gguf_out).resolve()
        if local_gguf.is_file():
            backup = local_gguf.with_name("lfm3_fh2_v1_q4km.gguf")
            if not backup.exists():
                shutil.copy2(local_gguf, backup)
                print(f"[lfm3-train] Backed up v1 GGUF -> {backup}", flush=True)

        _cli(["download", "-s", session, "/content/lfm3_system1_lora/train_report.json", str(Path(args.report_out).resolve())])
        _cli(["download", "-s", session, "/content/lfm3_system1_lora/lfm3_fh2_q4km.gguf", str(local_gguf)])
        print(f"\n[lfm3-train] SUCCESS! Downloaded LFM3 v2 Q4_K_M GGUF -> {local_gguf}", flush=True)
        return 0
    finally:
        if args.stop_after:
            print(f"[lfm3-train] Stopping Colab session '{session}' cleanly...", flush=True)
            _cli(["stop", "-s", session], check=False)


if __name__ == "__main__":
    os._exit(main())

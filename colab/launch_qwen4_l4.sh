#!/usr/bin/env bash
# ==============================================================================
# Qwen4-35B-A3B One-Click Launcher + Cloudflare Tunnel for Google Colab L4 (24GB)
# Part of the FreeHand (Frontier) x Harness² (Local Coding Worker) Bridge
# ==============================================================================
set -euo pipefail

BACKEND="${BACKEND:-llamacpp}"                   # llamacpp (recommended for L4) | ollama
HF_REPO="${HF_REPO:-bartowski/Qwen4-35B-A3B-GGUF}"
QUANT="${QUANT:-IQ4_XS}"                         # IQ4_XS (30.0 GB, best L4 fit) | Q4_K_M (34.7 GB)
CTX_SIZE="${CTX_SIZE:-24576}"                    # 24K ctx fits cleanly in 24GB L4 with Q8 KV cache
PORT="${PORT:-18080}"                            # 8080 is used by Colab's own Jupyter runtime!
WORK_DIR="${WORK_DIR:-/content/qwen4_l4}"
QWEN_API_KEY="${QWEN_API_KEY:-fh2-$(openssl rand -hex 12)}"

mkdir -p "${WORK_DIR}/bin" "${WORK_DIR}/models" "${WORK_DIR}/logs"

echo "=================================================================="
echo " Qwen4-35B-A3B Colab L4 Launcher + Cloudflare Tunnel"
echo " Backend : ${BACKEND}"
echo " Quant   : ${HF_REPO} (${QUANT})"
echo " Context : ${CTX_SIZE} tokens (Flash-Attn + Q8_0 KV Cache)"
echo "=================================================================="

# 1. Hardware & High-RAM Sanity Check + Auto VRAM Tuning (T4 15GB vs L4 24GB vs A100 40GB+)
GPU_VRAM_MIB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
  GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  echo "[GPU] Detected: ${GPU_INFO} (${GPU_VRAM_MIB} MiB)"
else
  echo "[WARN] No NVIDIA GPU detected! In Colab: Runtime -> Change runtime type -> GPU + High-RAM."
fi

# Auto-adjust context window & KV-cache quant for <20GB GPUs (e.g. T4 15GB) unless explicitly overridden
KV_CACHE_TYPE="${KV_CACHE_TYPE:-q8_0}"
if [[ "${GPU_VRAM_MIB}" -gt 0 && "${GPU_VRAM_MIB}" -lt 20000 ]]; then
  if [[ "${CTX_SIZE}" -gt 16384 ]]; then
    CTX_SIZE=16384
  fi
  # q4_0 KV cache frees ~1.2 GB VRAM on T4, allowing 3 more MoE layers on GPU (N_CPU_MOE 15 -> 12)
  KV_CACHE_TYPE="${KV_CACHE_TYPE_T4:-q4_0}"
  echo "[TUNE] <20 GB VRAM GPU detected (T4): CTX_SIZE=${CTX_SIZE}, KV_CACHE=${KV_CACHE_TYPE} for max GPU MoE residency."
fi

TOTAL_RAM_GB="$(awk '/MemTotal/ {printf "%.1f", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo "0")"
echo "[RAM] Host RAM: ${TOTAL_RAM_GB} GB"
if awk "BEGIN {exit !(${TOTAL_RAM_GB} < 40.0)}"; then
  echo "[WARN] Host RAM is under 40 GB (${TOTAL_RAM_GB} GB). Enable Colab 'High-RAM' so PLE N-gram / cold shards do not OOM."
fi

# 2. Install Cloudflared Tunnel Binary
CLOUDFLARED_BIN="${WORK_DIR}/bin/cloudflared"
if [[ ! -x "${CLOUDFLARED_BIN}" ]]; then
  echo "[1/4] Downloading cloudflared..."
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
    -o "${CLOUDFLARED_BIN}"
  chmod +x "${CLOUDFLARED_BIN}"
fi

# 3. Start Inference Backend (llama.cpp CUDA prebuilt OR Ollama)
pkill -f "llama-server" >/dev/null 2>&1 || true
pkill -f "cloudflared tunnel" >/dev/null 2>&1 || true

if [[ "${BACKEND}" == "llamacpp" ]]; then
  LLAMA_DIR="${WORK_DIR}/llama_cpp"
  mkdir -p "${LLAMA_DIR}"

  if [[ ! -x "${LLAMA_DIR}/llama-server" ]]; then
    echo "[2/4] Fetching latest prebuilt llama.cpp Ubuntu CUDA x64 release (qwen4_moe support)..."
    python3 - "${LLAMA_DIR}" <<'PY'
import json, os, sys, tarfile, urllib.request
dest = sys.argv[1]
req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8",
    headers={"User-Agent": "freehand-harness2-colab"},
)
releases = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
chosen_assets = []
chosen_tag = None
for rel in releases:
    assets = {a["name"]: a["browser_download_url"] for a in rel.get("assets", [])}
    llama_tar = next((n for n in assets if n.startswith("llama-") and "ubuntu-cuda-12" in n and n.endswith("x64.tar.gz")), None)
    cudart_tar = next((n for n in assets if n.startswith("cudart-llama-") and "ubuntu-cuda-12" in n and n.endswith("x64.tar.gz")), None)
    if llama_tar:
        chosen_tag = rel["tag_name"]
        chosen_assets.append((llama_tar, assets[llama_tar]))
        if cudart_tar:
            chosen_assets.append((cudart_tar, assets[cudart_tar]))
        break

if not chosen_assets:
    raise SystemExit("Could not locate prebuilt Ubuntu CUDA 12 x64 asset in ggml-org/llama.cpp releases.")

print(f"      Selected llama.cpp release: {chosen_tag}")
for name, url in chosen_assets:
    tar_path = os.path.join(dest, name)
    print(f"      Downloading {name}...")
    urllib.request.urlretrieve(url, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(dest)
    os.remove(tar_path)

# Flatten all binaries AND shared libraries (*.so*) from nested tar subfolders (including cudart-llama-*/)
for root, _, files in os.walk(dest):
    if root != dest:
        for f in files:
            src_f = os.path.join(root, f)
            dst_f = os.path.join(dest, f)
            if not os.path.exists(dst_f):
                os.rename(src_f, dst_f)
PY
    chmod +x "${LLAMA_DIR}/llama-server" || true
  fi

  # Ensure any nested cudart-llama-*/libcublas.so.12 & libcudart.so.12 from earlier runs are moved into LLAMA_DIR
  find "${LLAMA_DIR}" -mindepth 2 -type f \( -name "*.so" -o -name "*.so.*" \) -exec cp -Lf {} "${LLAMA_DIR}/" \; 2>/dev/null || true
  CUDART_SUBDIRS="$(find "${LLAMA_DIR}" -mindepth 1 -maxdepth 2 -type d | paste -sd: -)"
  export LD_LIBRARY_PATH="${LLAMA_DIR}:${CUDART_SUBDIRS}:${LD_LIBRARY_PATH:-}"
  export GGML_BACKEND_DIR="${LLAMA_DIR}"

  echo "[CUDA] Verifying llama-server GPU backend discovery:"
  "${LLAMA_DIR}/llama-server" --list-devices || true

  MODEL_FILE="Qwen4-35B-A3B-${QUANT}.gguf"
  MODEL_PATH="${WORK_DIR}/models/${MODEL_FILE}"
  if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "[3/4] Downloading ${HF_REPO}/${MODEL_FILE} via hf_transfer..."
    pip install -q -U "huggingface_hub[hf_transfer]"
    HF_HUB_ENABLE_HF_TRANSFER=1 python3 - "${HF_REPO}" "${MODEL_FILE}" "${WORK_DIR}/models" <<'PY'
import sys
from huggingface_hub import hf_hub_download
repo_id, filename, local_dir = sys.argv[1], sys.argv[2], sys.argv[3]
path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir)
print(f"      Downloaded model to: {path}")
PY
  else
    echo "[3/4] Reusing cached GGUF at ${MODEL_PATH}"
  fi

  echo "[4/4] Launching llama-server on 127.0.0.1:${PORT} (CUDA + MoE TPS optimized)..."
  CPU_THREADS="$(nproc 2>/dev/null || echo 8)"
  EXTRA_FIT_ARGS=()
  HELP_OUT="$("${LLAMA_DIR}/llama-server" --help 2>&1 || true)"

  # On <20GB GPUs (T4 15GB), keep 100% of all 40 layers' Attention + Shared Experts + q4_0 KV-cache on GPU
  # and offload only 12 layers of sparse routed MoE experts to High-RAM (with `--fit on` safety net)!
  if [[ "${GPU_VRAM_MIB}" -gt 0 && "${GPU_VRAM_MIB}" -lt 20000 && "${HELP_OUT}" == *"--n-cpu-moe"* ]]; then
    N_CPU_MOE="${N_CPU_MOE:-12}"
    EXTRA_FIT_ARGS+=(--n-cpu-moe "${N_CPU_MOE}")
    echo "      [TPS] Hybrid T4 split: 40/40 Attention on GPU + ${N_CPU_MOE}/40 sparse MoE layers in ${CPU_THREADS}-thread RAM"
  fi
  if [[ "${HELP_OUT}" == *"--fit"* ]]; then
    EXTRA_FIT_ARGS+=(--fit on)
    echo "      [TPS] Enabled native llama.cpp --fit on safety net"
  fi
  if [[ "${HELP_OUT}" == *"--no-reasoning-preserve"* ]]; then
    EXTRA_FIT_ARGS+=(--no-reasoning-preserve)
  fi

  nohup "${LLAMA_DIR}/llama-server" \
    --model "${MODEL_PATH}" \
    --alias "qwen4-35b-a3b" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --ctx-size "${CTX_SIZE}" \
    --n-gpu-layers 99 \
    --threads "${CPU_THREADS}" \
    --threads-batch "${CPU_THREADS}" \
    --batch-size 2048 \
    --ubatch-size 512 \
    --flash-attn on \
    --cache-type-k "${KV_CACHE_TYPE}" \
    --cache-type-v "${KV_CACHE_TYPE}" \
    --lazy-mode auto \
    --jinja \
    --parallel 1 \
    ${EXTRA_FIT_ARGS[@]+"${EXTRA_FIT_ARGS[@]}"} \
    --api-key "${QWEN_API_KEY}" \
    </dev/null > "${WORK_DIR}/logs/llama_server.log" 2>&1 &
  SERVER_PID=$!

elif [[ "${BACKEND}" == "ollama" ]]; then
  echo "[2/4] Installing Ollama..."
  if ! command -v ollama >/dev/null 2>&1; then
    apt-get -qq update && apt-get -qq install -y zstd pciutils
    curl -fsSL https://ollama.com/install.sh | sh
  fi
  export OLLAMA_HOST="127.0.0.1:${PORT}"
  export OLLAMA_FLASH_ATTENTION=1
  export OLLAMA_KV_CACHE_TYPE="q8_0"
  export OLLAMA_NUM_PARALLEL=1
  nohup ollama serve > "${WORK_DIR}/logs/llama_server.log" 2>&1 &
  SERVER_PID=$!
  sleep 4
  echo "[3/4] Pulling qwen4:35b-a3b..."
  ollama pull qwen4:35b-a3b
else
  echo "Unknown BACKEND=${BACKEND} (expected llamacpp or ollama)" >&2
  exit 1
fi

# Wait for local OpenAI endpoint readiness
echo "Waiting for local server on http://127.0.0.1:${PORT}/v1/models ..."
SERVER_READY=0
for i in $(seq 1 180); do
  if curl -fsS -H "Authorization: Bearer ${QWEN_API_KEY}" "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "      Local Qwen4-35B-A3B server is READY (PID ${SERVER_PID})."
    SERVER_READY=1
    break
  fi
  if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    echo "[ERROR] Server exited prematurely. Last 50 log lines:" >&2
    tail -n 50 "${WORK_DIR}/logs/llama_server.log" >&2
    exit 1
  fi
  if (( i % 10 == 0 )); then
    LAST_LINE="$(tail -n 1 "${WORK_DIR}/logs/llama_server.log" 2>/dev/null || true)"
    echo "      [still loading ${i}x2s] ${LAST_LINE:0:110}"
  fi
  sleep 2
done
if [[ "${SERVER_READY}" -ne 1 ]]; then
  echo "[ERROR] Server did not become ready within 360s. Last 50 log lines:" >&2
  tail -n 50 "${WORK_DIR}/logs/llama_server.log" >&2
  exit 1
fi

# 4. Start Cloudflare Quick Tunnel
TUNNEL_LOG="${WORK_DIR}/logs/cloudflared.log"
rm -f "${TUNNEL_LOG}"
nohup "${CLOUDFLARED_BIN}" tunnel --no-autoupdate --url "http://127.0.0.1:${PORT}" \
  </dev/null > "${TUNNEL_LOG}" 2>&1 &
TUNNEL_PID=$!

TUNNEL_URL=""
echo "Waiting for Cloudflare tunnel URL..."
for i in $(seq 1 30); do
  TUNNEL_URL="$(grep -oE 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "${TUNNEL_LOG}" | head -n1 || true)"
  if [[ -n "${TUNNEL_URL}" ]]; then
    break
  fi
  sleep 1
done

if [[ -z "${TUNNEL_URL}" ]]; then
  echo "[ERROR] Failed to obtain Cloudflare tunnel URL. Log:" >&2
  cat "${TUNNEL_LOG}" >&2
  exit 1
fi

MODEL_NAME="qwen4-35b-a3b"
[[ "${BACKEND}" == "ollama" ]] && MODEL_NAME="qwen4:35b-a3b"

cat > "${WORK_DIR}/tunnel_info.json" <<EOF
{
  "api_base": "${TUNNEL_URL}/v1",
  "api_key": "${QWEN_API_KEY}",
  "model": "${MODEL_NAME}",
  "backend": "${BACKEND}",
  "ctx_size": ${CTX_SIZE},
  "server_pid": ${SERVER_PID},
  "tunnel_pid": ${TUNNEL_PID}
}
EOF

echo ""
echo "=================================================================="
echo " QWEN4-35B-A3B COLAB L4 TUNNEL IS LIVE"
echo "=================================================================="
echo " API Base : ${TUNNEL_URL}/v1"
echo " API Key  : ${QWEN_API_KEY}"
echo " Model ID : ${MODEL_NAME}"
echo " Metadata : ${WORK_DIR}/tunnel_info.json"
echo "------------------------------------------------------------------"
echo " Run this on your local machine inside freehand-harness2:"
echo ""
echo "   python3 -m fh2 connect \\"
echo "     --api-base \"${TUNNEL_URL}/v1\" \\"
echo "     --api-key  \"${QWEN_API_KEY}\" \\"
echo "     --model    \"${MODEL_NAME}\""
echo "=================================================================="

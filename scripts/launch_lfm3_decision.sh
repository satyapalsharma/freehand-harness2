#!/usr/bin/env bash
# Launch a local LiquidAI LFM3-1.7B System-1 Decision & Clairic Extraction Server
# using llama.cpp's `llama-server` (~1.1 GB RAM, 256K ctx, <80ms single-forward-pass logprobs).
set -euo pipefail

LLAMA_BIN="${LLAMA_SERVER:-$HOME/.local/bin/llama-server}"
if [[ ! -x "$LLAMA_BIN" ]]; then
  LLAMA_BIN="$(command -v llama-server || true)"
fi
if [[ -z "$LLAMA_BIN" || ! -x "$LLAMA_BIN" ]]; then
  echo "ERROR: llama-server not found. Set LLAMA_SERVER=/path/to/llama-server or install llama.cpp." >&2
  exit 1
fi

HF_REPO="${HF_REPO:-LiquidAI/LFM3-1.7B-GGUF:Q4_K_M}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18081}"
CTX_SIZE="${CTX_SIZE:-32768}"
PARALLEL="${PARALLEL:-4}"
MODEL_ALIAS="${MODEL_ALIAS:-lfm3-1.7b}"
LOCAL_GGUF="${LOCAL_GGUF:-}"
LORA_PATH="${LORA_PATH:-}"

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -z "$LOCAL_GGUF" && -f "$PROJECT_DIR/.fh2/lfm3_fh2_q4km.gguf" ]]; then
  LOCAL_GGUF="$PROJECT_DIR/.fh2/lfm3_fh2_q4km.gguf"
fi
if [[ -z "$LORA_PATH" && -z "$LOCAL_GGUF" && -f "$PROJECT_DIR/.fh2/lfm3_fh2_lora.gguf" ]]; then
  LORA_PATH="$PROJECT_DIR/.fh2/lfm3_fh2_lora.gguf"
fi

echo "=================================================================="
echo " fh2 v4 System-1 Server (LFM3-1.7B Single-Forward-Pass + Clairic)"
echo " Binary   : $LLAMA_BIN"
if [[ -n "$LOCAL_GGUF" ]]; then
  echo " Model    : $LOCAL_GGUF (Fine-Tuned System-1 GGUF!)"
else
  echo " HF Model : $HF_REPO"
fi
if [[ -n "$LORA_PATH" ]]; then
  echo " LoRA     : $LORA_PATH"
fi
echo " Endpoint : http://${HOST}:${PORT}/v1"
echo " Context  : ${CTX_SIZE} tokens (Flash-Attn, parallel=${PARALLEL})"
echo "------------------------------------------------------------------"
echo " Test single-pass decision:"
echo "   python3 -m fh2 system1 decide \\"
echo "     --url http://${HOST}:${PORT}/v1 --model ${MODEL_ALIAS} \\"
echo "     --state 'diff=hard, SAT solver' --question 'Tier?' \\"
echo "     --options fast_exec,structured_eng,deep_algo"
echo ""
echo " Run fh2 v4 typed graph with live System-1:"
echo "   python3 -m fh2 --state-dir .fh2 graph --template auto \\"
echo "     --system1-url http://${HOST}:${PORT}/v1 --task '...' --workdir ."
echo "=================================================================="

CMD=("$LLAMA_BIN")
if [[ -n "$LOCAL_GGUF" ]]; then
  CMD+=(-m "$LOCAL_GGUF")
else
  CMD+=(-hf "$HF_REPO")
fi
if [[ -n "$LORA_PATH" ]]; then
  CMD+=(--lora "$LORA_PATH")
fi
CMD+=(
  --alias "$MODEL_ALIAS"
  --host "$HOST"
  --port "$PORT"
  --ctx-size "$CTX_SIZE"
  --flash-attn on
  --parallel "$PARALLEL"
  --reasoning off
  --reasoning-budget 0
  --no-reasoning-preserve
  --metrics
)
exec "${CMD[@]}"

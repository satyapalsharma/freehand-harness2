# `fh2` Setup, Local/Colab Worker Launch, and MCP Wiring Reference

Read this file only when `fh2` is missing on `PATH`, `qwen_ping.ok` is `false` in `fh2 doctor --ping --json`, or the user asks to wire `fh2` as an MCP server inside Antigravity, Claude Code, or OpenAI Codex.

## 1. Install `fh2` CLI (Zero External Pip Dependencies)

Requires Python 3.11+ and Git:

```bash
# From a local checkout:
uv tool install --editable /path/to/freehand-harness2
# Or with pipx / pip:
pipx install /path/to/freehand-harness2
```

## 2. Start or Connect the `Qwen4-35B-A3B` Coding Worker

### Option A — Local `llama.cpp` (`llama-server` on macOS Metal / Linux CUDA)

```bash
# Qwen4-35B-A3B Coding Worker on port 18080
llama-server -hf bartowski/Qwen4-35B-A3B-GGUF:IQ4_XS \
  --host 127.0.0.1 --port 18080 -c 24576 -fa on --jinja

# Optional: Local LFM3-1.7B System-1 Watchdog on port 18081
# (If offline, fh2 automatically uses its <1ms built-in heuristic System-1 fallback.)
llama-server -m /path/to/lfm3-1.7b-q4_k_m.gguf --host 127.0.0.1 --port 18081 -c 4096

# Register endpoint
fh2 connect --api-base http://127.0.0.1:18080/v1 --model qwen4-35b-a3b
```

### Option B — Ollama or vLLM / Any OpenAI-Compatible Local Server

```bash
# Example with Ollama on port 11434:
fh2 connect --api-base http://127.0.0.1:11434/v1 --model qwen4-35b-a3b
```

### Option C — Google Colab T4 / L4 GPU Tunnel

Run `python3 colab/one_click_mac_launch.py` (with `google-colab-cli`) or open `colab/Qwen4_35B_A3B_L4_Tunnel.ipynb` in Google Colab, then connect:

```bash
fh2 connect \
  --api-base "https://<your-tunnel>.trycloudflare.com/v1" \
  --api-key  "<printed-key>" \
  --model    "qwen4-35b-a3b"
```

## 3. Optional Native MCP Server (`fh2 mcp`)

`fh2` ships a built-in pure-Python stdio MCP server (`fh2 mcp`) exposing `fh2_doctor`, `fh2_connect`, `fh2_dispatch`, and `fh2_vote`:

- **Claude Code**:
  ```bash
  claude mcp add freehand-harness2 -- fh2 mcp
  ```
- **OpenAI Codex**:
  ```bash
  codex mcp add freehand-harness2 -- fh2 mcp
  ```
  *(or add `[mcp_servers.freehand-harness2]` with `command = "fh2"` and `args = ["mcp"]` in `~/.codex/config.toml`)*
- **Antigravity / Project `.mcp.json`**:
  ```json
  {
    "mcpServers": {
      "freehand-harness2": {
        "command": "fh2",
        "args": ["mcp"]
      }
    }
  }
  ```

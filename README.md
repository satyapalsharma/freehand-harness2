# FreeHand × Harness² (`fh2`)

**Frontier-Grade Coding Accuracy on Local Open Models — with a Zero-Dependency CLI & Localhost Web Studio (`fh2 ui`).**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-2563eb.svg)](#installation)
[![Dependencies: 0](https://img.shields.io/badge/pip%20dependencies-zero%20(stdlib)-15803d.svg)](#installation)
[![SWE-bench Verified 100](https://img.shields.io/badge/SWE--bench%20Verified%20(100)-71.0%25%20RAW%20%7C%2074.0%25%20Clean-7c3aed.svg)](#verified-benchmarks)
[![License: MIT](https://img.shields.io/badge/license-MIT-0f172a.svg)](LICENSE)

`fh2` unites two complementary agent harness philosophies into a single 3-tier software engineering engine:

1. **[Microsoft FreeHand](https://github.com/microsoft/FreeHand) Frontier Orchestrator (`fh2 v5`)** — A ~170-word minimalist loop with a single `bash` tool, self-editable `transcript.json`, and 3-tier token meter. The frontier model plans, delegates atomic coding chunks, and **sleeps at 0 tokens** while local models execute.
2. **Always-On Local `LFM3-1.7B` Passive Drift Watchdog (`$0`)** — Monitors the local worker's tool calls and `git diff` in a single forward pass. When progress is healthy, the frontier orchestrator stays asleep; on genuine semantic drift or loops, `LFM3` wakes FreeHand with a compact `≤500`-token stateless digest to `steer` or `abort`.
3. **[Google Research Harness²](https://github.com/google-research/harness2) `Qwen4-35B-A3B` Coding Worker + `>3`-Vote Quorum Evolution** — Executes heavy file reading, surgical editing, AST hooks, and test iterations inside an editable `c1..c8` harness surface (`systemprompt.md`, `guardrails.md`, `LongTermMEMORY.md`, `tool_guidance.md`, `sub_agents/`, `skills/`, `scripts/`, `hooks.json`). Whenever the orchestrator spots a recurring worker gap, it casts a vote (`fh2 vote`); once a feature receives **`> 3` votes (`4+`)**, `Harness²` automatically runs `Propose → Probe → Compose` verification before promoting `active_harness` to `v{N+1}`.

---

## Architecture

```mermaid
flowchart LR
    User["Developer (CLI or fh2 ui Browser Studio)"] --> FH["Frontier FreeHand Orchestrator (Gemini / OpenAI / OpenRouter / Solo $0)"]
    FH -- "1. Decompose & Dispatch Chunk (then sleeps @ 0 tokens)" --> QW["Local Qwen4-35B-A3B Worker (Google Harness² c1..c8)"]
    QW -- "read_file / edit_file / run_cmd + AST Hooks" --> Repo["Target Git Workspace"]
    QW -- "Tool & Diff Stream" --> LFM["Local LFM3-1.7B Watchdog ($0 Single-Pass)"]
    LFM -- "Healthy -> Stay Asleep (0 Frontier Tokens)" --> QW
    LFM -- "Drift Detected -> <=500-tok Digest" --> FH
    FH -- "2. Surgical Steer / Final Sign-Off" --> QW
    FH -- "3. Cast Vote (>3 Votes = 4+)" --> QDB["Quorum Ledger + Harness² Probe Gate"]
    QDB -- "Verified Pass-Rate Gain -> Promote v{N+1}" --> QW
```

---

## Why a Localhost Web Studio (`fh2 ui`) Instead of Electron?

Shipping an Electron desktop app adds ~250 MB of Chromium binaries and triggers macOS Gatekeeper warnings unless signed with a paid Apple Developer ID certificate.

Instead, `fh2` installs as a lightweight pure-Python CLI (`0` third-party pip packages) and serves a live **Localhost Web Studio** (`http://127.0.0.1:7860`) over Python's built-in `ThreadingHTTPServer` + **Server-Sent Events (SSE)**:

- **Works out-of-the-box on macOS, Linux, and Windows** with zero Gatekeeper popups and zero notarization cost.
- **Live SSE Streaming** of every FreeHand action, `LFM3-1.7B` drift check, `Qwen4-35B-A3B` tool call, 3-tier token savings meter, and colored `git diff`.
- **Hardened Localhost Security**: Bound to `127.0.0.1` by default, enforces `Host` and `Origin` checks against DNS-rebinding/CSRF, stores local API overrides with `0600` permissions inside `.fh2/`, and masks secrets across all API responses.

---

## Verified Benchmarks

Evaluated inside isolated **Podman** Linux containers across **100 real-world `SWE-bench Verified` repositories** (`Orig-50` + `Unseen-50` holdout with 0% instance overlap) and **50 `Terminal-Bench` multi-file engineering projects** using quantized `Qwen4-35B-A3B (IQ4_XS)`:

### 100-Repo `SWE-bench Verified` Summary

| Evaluation Slice | Resolved (RAW Podman) | Resolved (Clean-Env) | Frontier Tokens Saved | Empty Patches |
| :--- | :---: | :---: | :---: | :---: |
| **Orig-50 (`fh2 v5.1`)** | `35 / 50` (**70.0%**) | `35 / 50` (**70.0%**) | **85.15%** | `0 / 50` |
| **Unseen-50 Holdout (`fh2 v5.2`)** | `36 / 50` (**72.0%**) | `39 / 50` (**78.0%**) | **85.71%** | `0 / 50` |
| **Combined 100-Repo Total** | **`71 / 100` (71.0%)** | **`74 / 100` (74.0%)** | **85.71%** | **`0 / 100`** |

- **Unseen-50 Difficulty Breakdown (`fh2 v5.2`)**: Easy `16/19` (**84.2%** clean / `78.9%` raw) · Medium `20/26` (**76.9%** clean / `69.2%` raw) · Hard `3/5` (**60.0%**).
- **Speed**: `191.4s` median wall-clock time per SWE-bench repository (`290.1s` mean).

### Architecture Evolution (`v1.0` → `v5.2`)

| Version | Suite | Key Upgrade | Pass Rate | Frontier Saved |
| :--- | :--- | :--- | :---: | :---: |
| `fh2 v1.0` | Terminal-Bench 50 | Seed `Harness²` `c1..c8` + Solo `Qwen4-35B-A3B` | `72.0%` | `100.0%` |
| `fh2 v2.1` | Terminal-Bench 50 | `>3`-Vote Quorum Evolution + Plan-First-Then-Off Thinking | `84.0%` | `96.4%` |
| `fh2 v4.4` | Terminal-Bench 50 | Typed Andorra Graph + `LFM3-1.7B` System-1 + Gen/Fix Quotas | **`94.0%`** (`+22 pp`) | `94.8%` |
| `fh2 v5.1` | SWE-bench Verified (50) | FreeHand Minimal Loop + Passive `LFM3` Drift Watchdog | `70.0%` (`+16 pp` vs solo) | `85.15%` |
| `fh2 v5.2` | SWE-bench Unseen (50) | Stateless 500-tok Drift Wakeups + Precision Gate + Early-Exit | **`72.0%` RAW / `78.0%` Clean** | **`85.71%`** |

---

## Installation

Requires **Python 3.11+** and **Git**. `fh2` has **zero external pip runtime dependencies** (Google Research `Harness²` core is bundled cleanly under `fh2/_vendor/harness2`).

### Option 1: Zero-Install via `npx` (npm) or Global CLI (`uv` / `pipx`)

```bash
# Install globally from GitHub with uv (recommended):
uv tool install git+https://github.com/satyapalsharma/freehand-harness2.git

# Or run directly via npx once published to npm (zero pip/venv setup needed):
npx -y freehand-harness2 ui
npx -y freehand-harness2 install-skill

# Or from a local checkout:
uv tool install .
pipx install .
```

### Option 2: Standard Virtual Environment (`pip`)

```bash
git clone https://github.com/satyapalsharma/freehand-harness2.git
cd freehand-harness2
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Verify your installation:

```bash
fh2 --version
fh2 doctor
```

---

## Quickstart

### 1. Launch the Localhost Web Studio (`fh2 ui`)

```bash
fh2 ui
# Or use the top-level flag:
fh2 --ui
```

This starts the Web Studio at **`http://127.0.0.1:7860`** and opens your default browser automatically (pass `--no-open` on headless machines or `--port 8090` to customize the port):

- **Run Studio**: Pick any local Git repo, choose **Frontier + Qwen4** or **Solo Qwen4 (`$0` Local Mode)**, stream live dual-harness tool execution, stop runs anytime, and inspect colored `git diff` output.
- **Connections & Setup**: Point `fh2` at local `llama-server` / Ollama / Colab tunnels and optional Gemini, OpenAI, OpenRouter, or custom OpenAI-compatible Frontier APIs with 1-click live latency probes.
- **Harness² & Quorum**: Browse Qwen4's active `c1..c8` files (`systemprompt.md`, `guardrails.md`, `hooks.json`, `skills/`, `scripts/`), inspect the SQLite vote ledger, and cast votes to watch `Harness²` evolve live.
- **Sessions & Benchmarks**: Inspect saved FreeHand `transcript.json` histories and benchmark metrics.

### 2. Start Your `Qwen4-35B-A3B` Coding Worker (Local or Colab)

#### Local `llama.cpp` (`llama-server` on Apple Silicon Metal or NVIDIA CUDA)

```bash
# Start Qwen4-35B-A3B on port 18080
llama-server -hf bartowski/Qwen4-35B-A3B-GGUF:IQ4_XS \
  --host 127.0.0.1 --port 18080 -c 24576 -fa on --jinja

# (Optional) Start LFM3-1.7B System-1 Watchdog on port 18081
# If omitted, fh2 automatically uses its <1ms built-in heuristic System-1 fallback!
llama-server -m /path/to/lfm3-1.7b-q4_k_m.gguf --host 127.0.0.1 --port 18081 -c 4096

# Register the worker with fh2
fh2 connect --api-base http://127.0.0.1:18080/v1 --model qwen4-35b-a3b
```

#### Google Colab T4 / L4 GPU + Tunnel

Open [`colab/Qwen4_35B_A3B_L4_Tunnel.ipynb`](colab/Qwen4_35B_A3B_L4_Tunnel.ipynb) in Google Colab (or run `python3 colab/one_click_mac_launch.py` with `google-colab-cli`), then connect with the printed URL:

```bash
fh2 connect \
  --api-base "https://<your-tunnel>.trycloudflare.com/v1" \
  --api-key  "<printed-key>" \
  --model    "qwen4-35b-a3b"
```

### 3. Run Coding Tasks from the Terminal (`fh2 run`)

```bash
# Dual-Harness Mode (with GEMINI_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY exported)
export GEMINI_API_KEY="your-key"
fh2 run "Fix the timezone rounding bug in billing/invoices.py and add regression tests" \
  --workdir /path/to/repo \
  --verify "pytest -q"

# $0 Solo Local Mode (100% local Qwen4 + Harness² + Watchdog, zero Frontier API key required!)
fh2 run --solo "Add JSON output support to cli.py and verify tests pass" \
  --workdir /path/to/repo \
  --verify "pytest -q"
```

---

## Use Antigravity, Claude Code, or OpenAI Codex as the Frontier Orchestrator

Already have a subscription to **Google Antigravity**, **Anthropic Claude Code**, or **OpenAI Codex**? You do **not** need a separate pay-as-you-go API key.

`freehand-harness2` ships natively as a **universal Agent Skill**, **Plugin Bundle**, and **zero-dependency Stdio MCP Server (`fh2 mcp`)**. Your IDE/CLI agent acts as the **Microsoft FreeHand Frontier Orchestrator**, delegating 85–95% of heavy file reading, editing, and test-fix loops to your local or Colab `Qwen4-35B-A3B` worker (`Harness²` `c1..c8`), stretching your 5-hour / weekly frontier subscription quota by **5x–10x**.

### Option A — 1-Command Local Skill Install (via `fh2` CLI)

After installing `fh2`, run:

```bash
# Auto-detects & installs into Antigravity, Claude Code, OpenAI Codex, and ~/.agents/skills:
fh2 install-skill

# Or install as a full toggleable Antigravity Plugin bundle (with logo & starter prompts):
fh2 install-skill --target antigravity-plugin
```

### Option B — Install Directly from GitHub (Published Skill & Plugins)

Because this repository includes root [`skills/freehand-harness2/SKILL.md`](skills/freehand-harness2/SKILL.md), [`skills/freehand-harness2/agents/openai.yaml`](skills/freehand-harness2/agents/openai.yaml), [`plugin.json`](plugin.json), and [`.claude-plugin/`](.claude-plugin/plugin.json), users can install it straight from GitHub on all three platforms:

- **Universal `skills` CLI (Antigravity, Claude Code, Codex, Cursor)**:
  ```bash
  npx skills add satyapalsharma/freehand-harness2
  ```
- **OpenAI Codex (`$freehand-harness2`)**:
  Ask Codex: *"Install the `skills/freehand-harness2` skill from `satyapalsharma/freehand-harness2`"* (or invoke `$freehand-harness2` once installed).
- **Anthropic Claude Code (`/plugin` & `/freehand-harness2`)**:
  ```text
  /plugin marketplace add satyapalsharma/freehand-harness2
  /plugin install freehand-harness2
  ```
- **Google Antigravity Plugin**:
  Install via `fh2 install-skill --target antigravity-plugin` (creates `~/.gemini/config/plugins/freehand-harness2/`) or publish the repository root (`plugin.json` + `skills/` + `assets/logo.svg`) directly as an Antigravity plugin.

### Option C — Optional Zero-Dependency Stdio MCP Server (`fh2 mcp`)

In addition to `SKILL.md` (`fh2 dispatch --compact`), you can attach `fh2` as a native stdio MCP server exposing `fh2_doctor`, `fh2_connect`, `fh2_dispatch`, and `fh2_vote`:

```bash
# Claude Code
claude mcp add freehand-harness2 -- fh2 mcp

# OpenAI Codex
codex mcp add freehand-harness2 -- fh2 mcp

# Workspace .mcp.json (Antigravity / Claude Code)
fh2 install-skill --target workspace --with-mcp
```

---

## Event-Driven Modulator Runtime & Adversarial Witness Check (`fh2 v1.2`)

Inspired by [PathGuided Modulator](https://github.com/PathGuided/modulator) (Apache-2.0), `fh2 v1.2` wraps `Qwen4-35B-A3B` in a **0-upfront-token event-driven runtime layer** (`tool_result` & `finish` hooks, preserving 100% KV/prompt-cache stability and capped at `max_doses = 1` per gate so pre-existing broken suites never cause infinite refusal loops):

1. **Adversarial Witness Check (`fh2 witness` / `fh2 run --witness` / `fh2_witness` MCP)**: Clones the workspace into a fast disposable temporary copy (`<50 ms`, symlinking `.venv`/`node_modules`), runs an isolated clean-context Witness session to break edge cases, and **replays any failing probe in a second untouched workspace copy** — passing **only genuinely reproduced failures** back for repair.
2. **`green-checkpoint` & `pytest-empty-selection`**: Tracks passing test commands across equivalent launchers (`pytest`, `python -m pytest`, `uv run pytest`) to hold finish on regressions, and catches `collected 0 items` empty test selections immediately.
3. **Auto-Detected Stack Packs (`0` Prompt Tokens)**: Detects `tsconfig.json` (`ts-typecheck-before-finish` via `tsc --noEmit`), `Cargo.toml` (`rust`), `go.mod` (`go`), `manage.py` (`django`), and `pytest`/`mypy` automatically from workspace manifests.
4. **`missing-path {nearby}`, `recover-truncated-write` & `diff-hygiene`**: Attaches nearby directory entries on file-not-found errors (saving 1 full turn), reports exact opening lines on truncated `.py`/`.ts`/`.js`/`.rs`/`.go`/`.json` writes, and blocks leftover merge markers (`<<<<<<<`), `.only` test locks, or `.orig`/`.rej` files.

---

## Quorum-Driven `Harness²` Self-Evolution (`> 3` Votes Rule)

Instead of letting a single noisy prompt mutation corrupt the local worker's instructions, `fh2` combines **semantic vote bucketing** with Google `Harness²`'s **`Propose → Probe → Compose`** verification gate:

```bash
fh2 vote \
  --component guardrails \
  --feature enforce_minimal_diff_check \
  --proposal "Run git diff --stat before finishing to ensure zero unrelated files or test fixtures remain dirty."
```

- Votes `1..3` accumulate in SQLite (`.fh2/quorum.db`), grouping semantically equivalent feature slugs per `c1..c8` component.
- On the **4th vote (`> 3`)**, `fh2` synthesizes a candidate `Harness²` tree, replays archived coding chunks against both baseline and candidate harnesses, and promotes `.fh2/active_harness/` to `v{N+1}` **only if** probe pass-rate improves or holds without regression.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `fh2 ui` / `fh2 --ui` | Start the Localhost Web Studio (`http://127.0.0.1:7860`) and open in browser |
| `fh2 run "<task>" [--witness]` | Run a coding task end-to-end (`--workdir`, `--verify`, `--solo`, `--witness`) |
| `fh2 witness --task "<spec>"` | Run standalone Adversarial Witness Check in disposable copy (exits `1` on reproduced bug) |
| `fh2 install-skill` | Install `freehand-harness2` skill/plugin into Antigravity, Claude Code, and Codex |
| `fh2 mcp` | Start zero-dependency stdio MCP server (`fh2_doctor`, `fh2_dispatch`, `fh2_vote`, `fh2_witness`) |
| `fh2 doctor [--ping]` | Check Python, Git, active `Harness²` `c1..c8` tree, and live model latency |
| `fh2 connect` | Configure & smoke-test a local or Colab `Qwen4-35B-A3B` endpoint |
| `fh2 status` | Print active `Harness²` version, `c1..c8` character census, and quorum buckets |
| `fh2 dispatch [--compact]` | Dispatch an atomic coding chunk to `Qwen4-35B-A3B` (`--compact` for ~250-tok digest) |
| `fh2 vote` | Cast a vote toward a `c1..c8` `Harness²` upgrade (`>3` votes auto-evolves) |
| `fh2 orchestrate` | Low-level FreeHand v5 orchestrator runner (API, `carbon-bridge`, or `solo`) |
| `fh2 graph` | Run or export `fh2 v4` Andorra-style typed `Plan → Build → Verify` graphs |
| `fh2 system1` | Single-forward-pass `LFM3` decisions, Clairic extraction, and SFT dataset export |

---

## Development & Testing

```bash
pytest -q
```

---

## License & Credits

Released under the [MIT License](LICENSE).
- Bundles the pure-Python core of [Google Research `harness2`](https://github.com/google-research/harness2) under Apache-2.0 (`fh2/_vendor/harness2/LICENSE`).
- Frontier orchestration architecture inspired by [Microsoft `FreeHand`](https://github.com/microsoft/FreeHand) (MIT).
- Zero-token runtime gates and disposable-copy Adversarial Witness protocol inspired by [PathGuided `Modulator`](https://github.com/PathGuided/modulator) (Apache-2.0).

---
name: freehand-harness2
description: "Use the current Frontier coding agent (Antigravity, Claude Code, or OpenAI Codex) as a Microsoft FreeHand Orchestrator over a local or Colab Qwen4-35B-A3B coding worker running inside Google Harness² (c1..c8) with >3-vote quorum self-evolution. Activate when the user asks to solve coding tasks via fh2 / FreeHand / Harness², offload file reading, editing, and test loops to local or Colab Qwen4 to save frontier quota, cast quorum votes on Qwen4's harness, or open the fh2 Web Studio."
metadata:
  short-description: Frontier FreeHand orchestration over local Qwen4 on Harness²
---

# FreeHand × Harness² (`fh2`) — Host-Frontier Orchestrator Skill

When this skill is active, **you** (Antigravity, Claude Code, or OpenAI Codex) act as the **Frontier FreeHand Orchestrator**, while local or Colab **`Qwen4-35B-A3B`** (wrapped in Google **`Harness²`** `c1..c8` + local **`LFM3-1.7B`** System-1 drift bounds) executes the token-heavy file reading, surgical editing, AST hooks, and test iterations.

This division of labor achieves frontier-level coding accuracy (`74.0%` Clean-Env on 100 `SWE-bench Verified` repos, `94.0%` on `Terminal-Bench 50`) while **saving 85–95% of your frontier context window and subscription rate-limit quota**.

## Orchestration Workflow

### 1. Preflight Check

Verify `fh2` and the local/Colab `Qwen4-35B-A3B` endpoint in one command (or call the `fh2_doctor` MCP tool if `freehand-harness2` MCP is attached):

```bash
fh2 doctor --ping --json
```

- If `fh2` is not installed yet, or `qwen_ping.ok` is `false`, read [references/setup-and-mcp.md](references/setup-and-mcp.md) to install `fh2`, start local `llama-server` / Ollama or the Colab tunnel, or register `fh2 mcp`.

### 2. Stay Lean — Do Not Burn Frontier Tokens on Bulk Reading

Follow Microsoft FreeHand's low-interference principle:
- Run at most **1–2 lightweight orientation commands** (`git status --short`, `ls`, or targeted `rg -n "<symbol>"`) to identify candidate files and the right test command.
- **Do not** dump entire large source files into your own context or run iterative edit-test loops yourself when Qwen4 is online — delegate them as atomic chunks.

### 3. Delegate Atomic Chunks (`fh2 dispatch --compact` or `fh2_dispatch`)

Break the user's request into 1–3 bite-sized, verifiable coding chunks. Pass exact file paths, symbol names, edge cases, and a concrete `--verify` command:

```bash
fh2 dispatch --compact --auto-route --require-verify-run \
  --title "<3-8 word atomic goal>" \
  --workdir "<repo_path>" \
  --files "<comma_separated_rel_paths>" \
  --verify "<pytest_or_shell_test_cmd>" \
  --difficulty <easy|medium|hard> \
  --instruction "<clear spec: root cause or feature contract, exact symbols/files to touch, and invariants to preserve>"
```

*(If the `fh2_dispatch` MCP tool is available in your tool list, prefer calling `fh2_dispatch` directly instead of shell-escaping multi-line instructions.)*

Why `--compact` is mandatory:
- Returns a **~250-token JSON digest** (`ok`, `verified`, `escalate_requested`, `modified_files`, `summary`, `verify_output_tail`, `git_diff_stat`) and saves Qwen4's raw multi-turn trace to `trajectory_file` on disk so your frontier context stays tiny.

### 4. Handle Drift or Verification Failures Surgically

Inspect the JSON digest returned by `fh2 dispatch --compact`:
- **`ok: true` and `verified: true`**: Move to the next chunk (if multi-step) or proceed directly to Step 6 sign-off.
- **`escalate_requested: true` or `verified: false`**:
  1. Run `git diff` on the workspace and read `verify_output_tail` (only open `trajectory_file` if `git diff` does not explain the failure).
  2. Diagnose the exact root cause with your frontier reasoning and dispatch a short, surgical repair chunk giving Qwen4 the 2–4 line fix direction.

### 5. Evolve Qwen4's `Harness²` via Quorum Votes (`> 3` Votes Rule)

Whenever Qwen4 exhibits a **recurring harness-level weakness** (for example: editing existing test files instead of source files, leaving temporary scripts behind, skipping boundary checks, or over-reading before editing), cast a vote via CLI or `fh2_vote`:

```bash
fh2 vote \
  --component <guardrails|system_prompt|memory|tool_guidance|skills|scripts|hooks> \
  --feature <snake_case_feature_key> \
  --chunk-id "<chunk_id>" \
  --proposal "<concrete guardrail, skill workflow, or hook command to add>"
```

- Votes `1..3` accumulate in `.fh2/quorum.db` by semantic bucket.
- On the **4th vote (`> 3`)**, Google `Harness²` automatically runs `Propose → Probe → Compose` verification against archived chunks and promotes `.fh2/active_harness/` to `v{N+1}` if pass-rate holds or improves.

### 6. Fresh-Eyes Sign-Off

### 6. Adversarial Witness Check & Fresh-Eyes Sign-Off

`fh2 v1.2` automatically enforces 0-token Modulator runtime guards inside `Qwen4` (`missing-path` nearby discovery, multi-language EOF truncation recovery, `pytest-empty-selection`, `green-checkpoint` regression memory, auto-detected `typescript`/`rust`/`go`/`django` stack checks, and `diff-hygiene`, each capped at `max_doses=1`).

For complex or multi-requirement changes, run an isolated **Adversarial Witness Check** (`fh2 witness` CLI or `fh2_witness` MCP tool) before signing off:

```bash
fh2 witness --workdir "<repo_path>" --task "<original_task_spec>" --verify "<test_cmd>"
```

- Probes boundary/edge cases in a **disposable temporary copy** and replays any breaking command in a **second untouched copy** — reporting `reproduced_failure: true` (exit `1`) ONLY for genuinely reproduced bugs!
- Finally, check `git status --short` and `git diff --stat` to ensure clean patch hygiene before reporting completion.

## Launching the Visual Web Studio (`fh2 ui`)

If the user asks for a visual UI to monitor live SSE runs, configure local/Colab endpoints, or browse `Harness²` `c1..c8` files and Quorum votes in their browser:

```bash
fh2 ui
```

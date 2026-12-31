"""Harness² c1..c8 Editable Surface & Seed Coding Harness for Qwen4-35B-A3B."""

from __future__ import annotations

from pathlib import Path

from harness2.core import tree as harness_tree
from harness2.core.tree import SurfaceSpec

# Component map (human-friendly vote names -> canonical Harness² c1..c8 paths)
COMPONENT_ALIASES: dict[str, str] = {
    "system_prompt": "systemprompt.md",
    "c1": "systemprompt.md",
    "guardrails": "guardrails.md",
    "c2": "guardrails.md",
    "memory": "LongTermMEMORY.md",
    "c3": "LongTermMEMORY.md",
    "tool_guidance": "tool_descriptions/tool_guidance.md",
    "c4": "tool_descriptions/tool_guidance.md",
    "subagents": "sub_agents",
    "c5": "sub_agents",
    "skills": "skills",
    "c6": "skills",
    "scripts": "scripts",
    "c7": "scripts",
    "plugins": "hooks.json",
    "hooks": "hooks.json",
    "c8": "hooks.json",
}

QWEN_CODING_SURFACE = SurfaceSpec(
    name="opencode",
    always_on=(
        "systemprompt.md",
        "guardrails.md",
        "LongTermMEMORY.md",
        "tool_descriptions/tool_guidance.md",
    ),
    always_on_max=18_000,  # Tight cap tailored for 24K L4 context window & 3B-active MoE focus
    always_on_cap_reason=(
        "Qwen4-35B-A3B activates ~3B parameters per token on a 24K Colab L4 KV-cache; "
        "bloated always-on text degrades instruction adherence and steals output budget"
    ),
    skill_dir="skills",
    skill_name_rule="must_match",
    trigger_hint=(
        'Add a trigger bullet naming `{name}` to guardrails.md, e.g. '
        '"- When <situation>, load the `{name}` skill."'
    ),
    autotrigger_file="guardrails.md",
    trigger_line="- When {desc}, load the `{name}` skill.\n",
    subagent_requires_mode=True,
    plugin_dir=None,
    hooks_file="hooks.json",
    hook_events=frozenset({"PreToolUse", "PostToolUse", "Stop"}),
    compile_skill_scripts=True,
    reject_empty_always_on=True,
    stubs=(
        (
            "scripts/README.md",
            "<!-- c7: deterministic Python helpers staged into `.fh2_harness/scripts/<name>.py`. "
            "Invoke via `python3 .fh2_harness/scripts/<name>.py` or wire into hooks.json. -->\n",
        ),
        (
            "skills/README.md",
            "<!-- c6: on-demand coding workflows loaded with `load_skill`. "
            "Create `skills/<name>/SKILL.md` with frontmatter `name:` and `description:`. -->\n",
        ),
        (
            "sub_agents/README.md",
            "<!-- c5: clean-context Qwen4 helper subagents invoked via `delegate_subagent`. "
            "Create `sub_agents/<name>/AGENT.md` with `mode: subagent` and `description:`. -->\n",
        ),
    ),
)


class QwenCodingSubstrate:
    """Satisfies harness2.core.spec.SubstrateLike for Qwen4-35B-A3B coding rollouts."""

    name = "oc"

    def surface(self) -> SurfaceSpec:
        return QWEN_CODING_SURFACE


SEED_HARNESS: harness_tree.Tree = {
    "systemprompt.md": (
        "# Role: Qwen4-35B-A3B Atomic Coding Executor\n"
        "You execute bite-sized, well-scoped coding chunks delegated by a frontier orchestrator.\n"
        "Read the target files before editing, make minimal surgical edits, run verification "
        "commands to confirm behavior, and report concise factual results.\n"
    ),
    "guardrails.md": (
        "# Standing Coding Guardrails\n"
        "- Never guess file contents: call `read_file` on target files before `edit_file`.\n"
        "- Keep reasoning concise (`reasoning_effort: low` unless debugging subtle logic).\n"
        "- Do not modify unrelated files or reformat untouched functions.\n"
        "- Before finishing, run the chunk's test or verification command via `run_cmd`.\n"
        "- When fixing a failing test or bug in existing Python code, load the `surgical_bugfix` skill.\n"
    ),
    "LongTermMEMORY.md": (
        "# Persistent Coding Memory\n"
        "- Helper scripts from this harness are staged at `.fh2_harness/scripts/`.\n"
        "- Prefer exact `edit_file(path, old_text, new_text)` replacements over full file rewrites.\n"
    ),
    "tool_descriptions/tool_guidance.md": (
        "# Tool Interface Guidance\n"
        "- `read_file(path, start_line?, end_line?)`: inspect existing code with line context.\n"
        "- `edit_file(path, old_text, new_text)`: replace an exact unique block in an existing file.\n"
        "- `write_file(path, content)`: create a new file or intentionally replace a small file.\n"
        "- `run_cmd(command, timeout_s?)`: execute pytest, linters, or `.fh2_harness/scripts/*.py`.\n"
        "- `load_skill(name)`: load specialized step-by-step instructions from `skills/<name>/SKILL.md`.\n"
        "- `delegate_subagent(name, prompt)`: run an isolated subagent from `sub_agents/<name>/AGENT.md`.\n"
    ),
    "skills/surgical_bugfix/SKILL.md": (
        "---\n"
        "name: surgical_bugfix\n"
        "description: fixing a failing test or bug in existing Python code\n"
        "---\n"
        "1. Reproduce the failure first with `run_cmd`.\n"
        "2. Inspect the exact failing function and edge cases with `read_file`.\n"
        "3. Apply the smallest `edit_file` change that resolves the root cause.\n"
        "4. Re-run `python3 .fh2_harness/scripts/ast_check.py` and the test command.\n"
    ),
    "scripts/ast_check.py": (
        '"""Deterministic Python syntax check across modified .py files in workspace."""\n'
        "import ast\n"
        "import pathlib\n"
        "import sys\n\n"
        "root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '.')\n"
        "errors = []\n"
        "for path in sorted(root.rglob('*.py')):\n"
        "    if any(part.startswith('.') or part == '__pycache__' for part in path.parts):\n"
        "        continue\n"
        "    try:\n"
        "        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))\n"
        "    except SyntaxError as exc:\n"
        "        errors.append(f'{path}:{exc.lineno}: {exc.msg}')\n"
        "if errors:\n"
        "    print('SYNTAX_ERRORS:\\n' + '\\n'.join(errors))\n"
        "    raise SystemExit(1)\n"
        "print('AST_OK')\n"
    ),
    "hooks.json": (
        "{\n"
        '  "hooks": {\n'
        '    "PostToolUse": [\n'
        "      {\n"
        '        "matcher": "edit_file|write_file",\n'
        '        "hooks": [\n'
        "          {\n"
        '            "type": "command",\n'
        '            "command": "python3 .fh2_harness/scripts/ast_check.py ."\n'
        "          }\n"
        "        ]\n"
        "      }\n"
        "    ]\n"
        "  }\n"
        "}\n"
    ),
}


def normalize_component(name: str) -> str:
    key = name.strip().lower().replace("-", "_")
    return COMPONENT_ALIASES.get(key, name.strip())


def ensure_seed_harness(harness_dir: Path | str) -> Path:
    """Create and validate the v0 Qwen4-35B-A3B coding harness if not already initialized."""
    dest = Path(harness_dir)
    if not harness_tree.is_tree(QWEN_CODING_SURFACE, dest):
        tree_copy = dict(SEED_HARNESS)
        harness_tree.autotrigger(QWEN_CODING_SURFACE, tree_copy)
        harness_tree.validate(QWEN_CODING_SURFACE, tree_copy, allow_subagents=True)
        harness_tree.write_tree(QWEN_CODING_SURFACE, tree_copy, dest, stubs=True)
    return dest

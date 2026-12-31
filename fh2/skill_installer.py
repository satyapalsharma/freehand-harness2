"""1-Command Skill & Plugin Installer (`fh2 install-skill`) for Antigravity, Codex, and Claude Code.

Installs the bundled `freehand-harness2` Agent Skill (`SKILL.md`, `agents/openai.yaml`,
`references/`, `assets/logo.svg`) into:
  - Google Antigravity (`~/.gemini/config/skills/freehand-harness2` or plugin `~/.gemini/config/plugins/freehand-harness2`)
  - Universal `.agents` directory (`~/.agents/skills/freehand-harness2`)
  - Anthropic Claude Code (`~/.claude/skills/freehand-harness2`)
  - OpenAI Codex (`$CODEX_HOME/skills/freehand-harness2` or `~/.codex/skills/freehand-harness2`)
  - Project Workspace (`.agents/skills/freehand-harness2` or `.claude/skills/freehand-harness2`)
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from . import PACKAGE_DIR, PACKAGE_ROOT, __version__

SKILL_NAME = "freehand-harness2"


def locate_bundled_skill_dir() -> Path:
    """Locate `freehand-harness2` skill source from either packaged wheel data or repo checkout."""
    pkg_copy = PACKAGE_DIR / "skill_data" / SKILL_NAME
    if (pkg_copy / "SKILL.md").is_file():
        return pkg_copy
    repo_copy = PACKAGE_ROOT / "skills" / SKILL_NAME
    if (repo_copy / "SKILL.md").is_file():
        return repo_copy
    raise FileNotFoundError(
        f"Bundled skill `{SKILL_NAME}/SKILL.md` not found in {pkg_copy} or {repo_copy}."
    )


def _copy_skill_tree(src: Path, dst: Path) -> Path:
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    elif dst.is_dir():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
    return dst


def build_antigravity_plugin_manifest() -> dict[str, Any]:
    return {
        "name": SKILL_NAME,
        "displayName": "FreeHand × Harness²",
        "version": __version__,
        "description": (
            "Use Antigravity as the Frontier FreeHand Orchestrator while delegating heavy file reading, "
            "code editing, and test loops to local/Colab Qwen4-35B-A3B on Google Harness² with >3-vote quorum evolution."
        ),
        "logo": "assets/logo.svg",
        "suggestedPrompts": [
            "Use freehand-harness2 to check my local Qwen4 worker and solve a bug in this repo",
            "Decompose this feature into atomic chunks for Qwen4-35B-A3B and verify the final git diff",
            "Launch the fh2 Localhost Web Studio so I can inspect Harness² c1..c8 and quorum votes",
        ],
    }


def resolve_target_paths(
    target: str = "auto",
    *,
    home_dir: Path | None = None,
    workspace_dir: Path | None = None,
) -> dict[str, Path]:
    """Return `{platform_label: destination_path}` for requested install target(s)."""
    home = (home_dir or Path.home()).expanduser().resolve()
    ws = (workspace_dir or Path.cwd()).expanduser().resolve()
    codex_home = Path(os.environ.get("CODEX_HOME", str(home / ".codex"))).expanduser().resolve()

    t = (target or "auto").strip().lower()
    targets: dict[str, Path] = {}

    if t == "workspace":
        targets["workspace-agents"] = ws / ".agents" / "skills" / SKILL_NAME
        return targets
    if t == "workspace-claude":
        targets["workspace-claude"] = ws / ".claude" / "skills" / SKILL_NAME
        return targets
    if t == "antigravity":
        targets["antigravity-skill"] = home / ".gemini" / "config" / "skills" / SKILL_NAME
        return targets
    if t == "antigravity-plugin":
        targets["antigravity-plugin"] = home / ".gemini" / "config" / "plugins" / SKILL_NAME
        return targets
    if t == "claude":
        targets["claude-code"] = home / ".claude" / "skills" / SKILL_NAME
        return targets
    if t == "codex":
        targets["codex"] = codex_home / "skills" / SKILL_NAME
        return targets
    if t == "agents":
        targets["universal-agents"] = home / ".agents" / "skills" / SKILL_NAME
        return targets

    if t == "all":
        return {
            "antigravity-skill": home / ".gemini" / "config" / "skills" / SKILL_NAME,
            "universal-agents": home / ".agents" / "skills" / SKILL_NAME,
            "claude-code": home / ".claude" / "skills" / SKILL_NAME,
            "codex": codex_home / "skills" / SKILL_NAME,
        }

    # `auto`: install into every coding agent platform currently present on the user's machine!
    if (home / ".gemini" / "config").is_dir():
        targets["antigravity-skill"] = home / ".gemini" / "config" / "skills" / SKILL_NAME
    if (home / ".agents").is_dir():
        targets["universal-agents"] = home / ".agents" / "skills" / SKILL_NAME
    if (home / ".claude").is_dir():
        targets["claude-code"] = home / ".claude" / "skills" / SKILL_NAME
    if codex_home.is_dir():
        targets["codex"] = codex_home / "skills" / SKILL_NAME

    if not targets:
        # Default fallback on brand-new machines
        targets["universal-agents"] = home / ".agents" / "skills" / SKILL_NAME
    return targets


def install_skills(
    target: str = "auto",
    *,
    home_dir: Path | None = None,
    workspace_dir: Path | None = None,
    write_workspace_mcp: bool = False,
) -> dict[str, Any]:
    src = locate_bundled_skill_dir()
    dest_map = resolve_target_paths(target, home_dir=home_dir, workspace_dir=workspace_dir)
    installed: list[dict[str, str]] = []

    for label, dst in dest_map.items():
        if label == "antigravity-plugin":
            if dst.exists():
                shutil.rmtree(dst)
            (dst / "skills").mkdir(parents=True, exist_ok=True)
            _copy_skill_tree(src, dst / "skills" / SKILL_NAME)
            logo_src = src / "assets" / "logo.svg"
            if logo_src.is_file():
                (dst / "assets").mkdir(parents=True, exist_ok=True)
                shutil.copy2(logo_src, dst / "assets" / "logo.svg")
            (dst / "plugin.json").write_text(
                json.dumps(build_antigravity_plugin_manifest(), indent=2) + "\n",
                encoding="utf-8",
            )
            installed.append({"platform": label, "path": str(dst), "kind": "plugin"})
        else:
            _copy_skill_tree(src, dst)
            installed.append({"platform": label, "path": str(dst), "kind": "skill"})

    mcp_path_written = ""
    if write_workspace_mcp:
        ws = (workspace_dir or Path.cwd()).expanduser().resolve()
        mcp_file = ws / ".mcp.json"
        doc: dict[str, Any] = {"mcpServers": {}}
        if mcp_file.is_file():
            try:
                loaded = json.loads(mcp_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    doc = loaded
            except json.JSONDecodeError:
                pass
        servers = doc.setdefault("mcpServers", {})
        fh2_bin = shutil.which("fh2") or "fh2"
        servers["freehand-harness2"] = {
            "command": fh2_bin,
            "args": ["mcp"],
        }
        mcp_file.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        mcp_path_written = str(mcp_file)

    return {
        "ok": True,
        "skill": SKILL_NAME,
        "version": __version__,
        "source": str(src),
        "installed": installed,
        "workspace_mcp_config": mcp_path_written,
    }

"""Persistent Studio & CLI configuration for FreeHand x Harness² (`fh2`).

Stores user settings in `<state_dir>/ui_config.json` (permissions `0600` when any secret key
is saved locally) and bridges seamlessly with `.fh2/tunnel.json` (`TunnelConfig`).
Never exposes raw API keys in public status dicts (`mask_secret()`).
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .tunnel import TunnelConfig

UI_CONFIG_FILE = "ui_config.json"

FRONTIER_PRESETS: dict[str, dict[str, str]] = {
    "gemini": {
        "label": "Google Gemini (OpenAI-Compat)",
        "api_base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-pro",
        "api_key_env": "GEMINI_API_KEY",
    },
    "openai": {
        "label": "OpenAI",
        "api_base": "https://api.openai.com/v1",
        "model": "gpt-4.1",
        "api_key_env": "OPENAI_API_KEY",
    },
    "openrouter": {
        "label": "OpenRouter",
        "api_base": "https://openrouter.ai/api/v1",
        "model": "anthropic/claude-sonnet-4",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "custom": {
        "label": "Custom OpenAI-Compatible API",
        "api_base": "http://127.0.0.1:8000/v1",
        "model": "deepseek-chat",
        "api_key_env": "OPENAI_API_KEY",
    },
    "solo": {
        "label": "Solo Qwen4-35B-A3B ($0 Local / No Frontier Key)",
        "api_base": "",
        "model": "solo-qwen4",
        "api_key_env": "",
    },
    "carbon-bridge": {
        "label": "Antigravity Carbon File-Queue Bridge",
        "api_base": "",
        "model": "gemini-4-carbon",
        "api_key_env": "",
    },
}


def mask_secret(value: str) -> str:
    """Return a masked token preview (`sk-...a9b2`) without leaking credentials."""
    s = (value or "").strip()
    if not s or s == "none":
        return ""
    if len(s) <= 8:
        return "••••••••"
    return f"{s[:4]}••••{s[-4:]}"


@dataclass
class StudioConfig:
    frontier_provider: str = "auto"  # auto | gemini | openai | openrouter | custom | solo | carbon-bridge
    frontier_api_base: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    frontier_model: str = "gemini-2.5-pro"
    frontier_api_key_env: str = "GEMINI_API_KEY"
    frontier_api_key: str = ""
    qwen_api_base: str = "http://127.0.0.1:18080/v1"
    qwen_api_key: str = "none"
    qwen_model: str = "qwen4-35b-a3b"
    qwen_reasoning_effort: str = "low"
    system1_url: str = "http://127.0.0.1:18081/v1"
    system1_model: str = "lfm3-1.7b"
    system1_mode: str = "auto"
    default_workdir: str = ""
    max_orchestrator_turns: int = 12

    @classmethod
    def load(cls, state_dir: Path | str = Path(".fh2")) -> StudioConfig:
        root = Path(state_dir)
        cfg = cls(default_workdir=str(Path.cwd()))

        # Hydrate Qwen4 settings from existing tunnel.json or env if present
        try:
            tcfg = TunnelConfig.load(root)
            cfg.qwen_api_base = tcfg.api_base
            cfg.qwen_api_key = tcfg.api_key
            cfg.qwen_model = tcfg.model
            cfg.qwen_reasoning_effort = tcfg.reasoning_effort
        except FileNotFoundError:
            pass

        path = root / UI_CONFIG_FILE
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        if k in cls.__dataclass_fields__ and v is not None:
                            setattr(cfg, k, v)
            except json.JSONDecodeError:
                pass

        if not cfg.default_workdir:
            cfg.default_workdir = str(Path.cwd())
        return cfg

    def save(self, state_dir: Path | str = Path(".fh2")) -> Path:
        root = Path(state_dir)
        root.mkdir(parents=True, exist_ok=True)
        path = root / UI_CONFIG_FILE
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass

        # Keep tunnel.json synchronized so CLI commands (`fh2 dispatch`, `fh2 status`) work seamlessly
        if self.qwen_api_base:
            tcfg = TunnelConfig(
                api_base=self.qwen_api_base.rstrip("/"),
                api_key=self.qwen_api_key or "none",
                model=self.qwen_model or "qwen4-35b-a3b",
                reasoning_effort=self.qwen_reasoning_effort or "low",
            )
            tpath = tcfg.save(root)
            try:
                os.chmod(tpath, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
        return path

    def resolve_frontier(self) -> dict[str, str]:
        """Resolve effective `(provider, api_base, model, api_key, api_key_source)`."""
        prov = (self.frontier_provider or "auto").strip().lower()
        if prov == "auto":
            if self.frontier_api_key:
                prov = "custom"
            elif os.environ.get("GEMINI_API_KEY"):
                prov = "gemini"
            elif os.environ.get("OPENAI_API_KEY"):
                prov = "openai"
            elif os.environ.get("OPENROUTER_API_KEY"):
                prov = "openrouter"
            else:
                prov = "solo"

        preset = FRONTIER_PRESETS.get(prov, FRONTIER_PRESETS["custom"])
        if prov in ("solo", "carbon-bridge"):
            return {
                "provider": prov,
                "api_base": "",
                "model": self.frontier_model if prov == "carbon-bridge" and self.frontier_model else preset["model"],
                "api_key": "",
                "api_key_source": "not_required",
            }

        # Use preset defaults when provider was auto-detected or fields match another preset's blank state
        if self.frontier_provider == "auto" and prov in FRONTIER_PRESETS:
            api_base = preset["api_base"]
            model = preset["model"]
            key_env = preset["api_key_env"]
        else:
            api_base = (self.frontier_api_base or preset["api_base"]).rstrip("/")
            model = self.frontier_model or preset["model"]
            key_env = self.frontier_api_key_env or preset["api_key_env"]

        if self.frontier_api_key:
            return {
                "provider": prov,
                "api_base": api_base,
                "model": model,
                "api_key": self.frontier_api_key,
                "api_key_source": "ui_config",
            }
        env_val = os.environ.get(key_env, "") if key_env else ""
        return {
            "provider": prov,
            "api_base": api_base,
            "model": model,
            "api_key": env_val,
            "api_key_source": f"env:{key_env}" if env_val else f"missing:{key_env}",
        }

    def to_tunnel_config(self) -> TunnelConfig:
        return TunnelConfig(
            api_base=(self.qwen_api_base or "http://127.0.0.1:18080/v1").rstrip("/"),
            api_key=self.qwen_api_key or "none",
            model=self.qwen_model or "qwen4-35b-a3b",
            reasoning_effort=self.qwen_reasoning_effort or "low",
        )

    def to_public_dict(self) -> dict[str, Any]:
        resolved = self.resolve_frontier()
        return {
            "frontier_provider": self.frontier_provider,
            "resolved_frontier_provider": resolved["provider"],
            "resolved_frontier_model": resolved["model"],
            "frontier_api_base": self.frontier_api_base,
            "frontier_model": self.frontier_model,
            "frontier_api_key_env": self.frontier_api_key_env,
            "has_frontier_api_key": bool(resolved["api_key"]),
            "frontier_api_key_masked": mask_secret(resolved["api_key"]),
            "frontier_api_key_source": resolved["api_key_source"],
            "qwen_api_base": self.qwen_api_base,
            "qwen_model": self.qwen_model,
            "qwen_reasoning_effort": self.qwen_reasoning_effort,
            "has_qwen_api_key": bool(self.qwen_api_key and self.qwen_api_key != "none"),
            "qwen_api_key_masked": mask_secret(self.qwen_api_key),
            "system1_url": self.system1_url,
            "system1_model": self.system1_model,
            "system1_mode": self.system1_mode,
            "default_workdir": self.default_workdir,
            "max_orchestrator_turns": self.max_orchestrator_turns,
            "presets": FRONTIER_PRESETS,
        }

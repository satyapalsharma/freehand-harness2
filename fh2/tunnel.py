#!/usr/bin/env python3
"""Health check & connection manager for the Colab L4 Cloudflare Tunnel."""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_STATE_DIR = Path(".fh2")
TUNNEL_CONFIG_FILE = "tunnel.json"


@dataclass
class TunnelConfig:
    api_base: str
    api_key: str
    model: str = "qwen4-35b-a3b"
    reasoning_effort: str = "low"
    max_tokens: int = 4096
    verified_at: float = 0.0
    latency_ms: float = 0.0

    @classmethod
    def load(cls, state_dir: Path | str = DEFAULT_STATE_DIR) -> TunnelConfig:
        env_base = os.environ.get("QWEN_API_BASE")
        if env_base:
            return cls(
                api_base=env_base.rstrip("/"),
                api_key=os.environ.get("QWEN_API_KEY", "none"),
                model=os.environ.get("QWEN_MODEL", "qwen4-35b-a3b"),
                reasoning_effort=os.environ.get("QWEN_REASONING_EFFORT", "low"),
            )
        cfg_path = Path(state_dir) / TUNNEL_CONFIG_FILE
        if not cfg_path.is_file():
            raise FileNotFoundError(
                f"No Colab tunnel configured at {cfg_path}. "
                "Run `python3 -m fh2 connect --api-base <TUNNEL_URL>/v1 --api-key <KEY>` "
                "or set QWEN_API_BASE."
            )
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def save(self, state_dir: Path | str = DEFAULT_STATE_DIR) -> Path:
        root = Path(state_dir)
        root.mkdir(parents=True, exist_ok=True)
        path = root / TUNNEL_CONFIG_FILE
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return path


def _ssl_context() -> ssl.SSLContext:
    cafile = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if cafile and os.path.isfile(cafile):
        return ssl.create_default_context(cafile=cafile)
    try:
        import certifi  # type: ignore[import-not-found]
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _open_url(req: urllib.request.Request, timeout: float, *, retries: int = 15):
    host = urllib.request.urlparse(req.full_url).hostname or ""
    ctx = _ssl_context() if req.full_url.startswith("https://") else None
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            if host in ("127.0.0.1", "localhost", "::1"):
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                return opener.open(req, timeout=timeout)
            return urllib.request.urlopen(req, timeout=timeout, context=ctx)
        except urllib.error.URLError as exc:
            last_err = exc
            # Newly created *.trycloudflare.com subdomains take ~3-10s for DNS propagation
            if "nodename nor servname" in str(exc) or "Name or service not known" in str(exc):
                if attempt + 1 < retries:
                    time.sleep(2.5)
                    continue
            raise
    assert last_err is not None
    raise last_err


def probe_tunnel(
    api_base: str,
    api_key: str,
    model: str = "qwen4-35b-a3b",
    *,
    smoke_chat: bool = True,
    timeout: float = 150.0,
) -> dict[str, Any]:
    """Verify `/v1/models` (and optionally a 1-turn `/v1/chat/completions`) over the tunnel."""
    base = api_base.rstrip("/")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "freehand-harness2/0.1",
    }
    if api_key and api_key != "none":
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.perf_counter()
    req = urllib.request.Request(f"{base}/models", headers=headers, method="GET")
    with _open_url(req, timeout=timeout) as resp:
        models_body = json.loads(resp.read().decode("utf-8"))
    models_ms = round((time.perf_counter() - t0) * 1000, 1)

    available = [m.get("id", "") for m in models_body.get("data", []) if isinstance(m, dict)]
    result: dict[str, Any] = {
        "ok": True,
        "api_base": base,
        "available_models": available,
        "selected_model": model,
        "models_latency_ms": models_ms,
    }

    if smoke_chat:
        chat_payload = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with the exact word READY."}],
                "max_tokens": 16,
                "temperature": 0.0,
                "reasoning_effort": "off",
            }
        ).encode("utf-8")
        t1 = time.perf_counter()
        chat_req = urllib.request.Request(
            f"{base}/chat/completions", data=chat_payload, headers=headers, method="POST"
        )
        with _open_url(chat_req, timeout=timeout) as resp:
            chat_body = json.loads(resp.read().decode("utf-8"))
        result["chat_latency_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        choices = chat_body.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        result["smoke_reply"] = (msg.get("content") or "").strip()[:120]

    return result

"""Portable runtime configuration and secret resolution."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


def load_local_env(path: Path) -> None:
    """Load recognized local values without overriding process variables."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key in {"GROQ_API_KEY", "GROQ_MODEL"} and key not in os.environ:
            os.environ[key] = value


def resolve_runtime_secret(
    name: str,
    streamlit_secrets: Mapping[str, object] | None = None,
    default: str | None = None,
) -> str | None:
    """Resolve a secret from process environment, then Streamlit secrets."""
    if os.getenv("GROQ_DISABLED", "").strip().lower() in {"1", "true", "yes"}:
        return default
    process_value = os.getenv(name)
    if process_value:
        return process_value
    if streamlit_secrets is not None:
        value = streamlit_secrets.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return default

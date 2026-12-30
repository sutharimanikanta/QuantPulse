from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.runtime_config import load_local_env, resolve_runtime_secret


class RuntimeConfigTests(unittest.TestCase):
    def test_streamlit_secret_is_used_when_environment_is_missing(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                resolve_runtime_secret("GROQ_API_KEY", {"GROQ_API_KEY": "cloud-key"}),
                "cloud-key",
            )

    def test_environment_takes_precedence_over_streamlit_secret(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": "environment-key"}, clear=True):
            self.assertEqual(
                resolve_runtime_secret(
                    "GROQ_API_KEY", {"GROQ_API_KEY": "cloud-key"}
                ),
                "environment-key",
            )

    def test_local_env_loader_does_not_override_process(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ".env"
            path.write_text("GROQ_API_KEY=file-key\n", encoding="utf-8")
            with patch.dict(os.environ, {"GROQ_API_KEY": "process-key"}, clear=True):
                load_local_env(path)
                self.assertEqual(os.getenv("GROQ_API_KEY"), "process-key")

    def test_missing_value_returns_default(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                resolve_runtime_secret("GROQ_MODEL", {}, "default-model"),
                "default-model",
            )

    def test_explicit_disable_ignores_available_secret(self) -> None:
        with patch.dict(os.environ, {"GROQ_DISABLED": "1"}, clear=True):
            self.assertIsNone(
                resolve_runtime_secret(
                    "GROQ_API_KEY", {"GROQ_API_KEY": "cloud-key"}
                )
            )


if __name__ == "__main__":
    unittest.main()

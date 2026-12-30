from __future__ import annotations

import tempfile
import unittest
import urllib.error
import os
from unittest.mock import patch
from pathlib import Path

from src.ai_evaluator import build_ai_context, evaluate_question


class AIEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = {
            "latest_decision": {
                "session": "2026-01-05",
                "action": "BUY",
                "score": 0.71,
            },
            "factor_scores": {"trend_persistence": 0.9},
            "system_health": {
                "overall": "WARNING",
                "checks": [
                    {
                        "name": "data_freshness",
                        "status": "WARNING",
                        "explanation": "Cached data is stale.",
                    }
                ],
            },
            "paper_trading": {
                "equity": 100_500.0,
                "realized_pnl": 500.0,
                "unrealized_pnl": 0.0,
            },
            "historical_scorecard": {
                "strategy": {"total_return": -0.15},
                "niftybees_buy_hold": {"total_return": 1.68},
            },
            "ablation": [
                {
                    "scenario": "baseline",
                    "total_return": -0.06,
                }
            ],
            "cost_sensitivity": [],
        }

    def test_missing_key_uses_measured_fallback(self) -> None:
        result = evaluate_question(
            "Why is the strategy weak?", self.context, api_key=""
        )
        self.assertFalse(result["ai_available"])
        self.assertEqual(result["mode"], "deterministic_fallback")
        self.assertIn("-15.00%", result["answer"])
        self.assertIn("168.00%", result["answer"])

    def test_explicit_disable_prevents_environment_key_use(self) -> None:
        with patch.dict(
            os.environ,
            {"GROQ_DISABLED": "1", "GROQ_API_KEY": "must-not-be-used"},
            clear=True,
        ):
            result = evaluate_question("Assess health", self.context)
        self.assertFalse(result["ai_available"])
        self.assertIn("Groq is explicitly disabled", result["answer"])

    def test_buy_question_returns_measured_checklist(self) -> None:
        result = evaluate_question(
            "What should I check before a BUY signal?", self.context, api_key=""
        )
        self.assertIn("data freshness and OHLC validation", result["answer"])
        self.assertIn("paper research", result["answer"])
        self.assertIn("not a purchase recommendation", result["answer"])

    def test_api_failure_uses_fallback(self) -> None:
        def fail(url, payload, headers):
            self.assertNotIn("api_key", payload)
            raise TimeoutError("test")

        result = evaluate_question(
            "Assess health", self.context, api_key="test-key", post=fail
        )
        self.assertFalse(result["ai_available"])
        self.assertIn("Groq evaluation failed", result["answer"])

    def test_http_403_gives_safe_key_guidance(self) -> None:
        def forbidden(url, payload, headers):
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)

        result = evaluate_question(
            "Assess health", self.context, api_key="secret-value", post=forbidden
        )
        self.assertFalse(result["ai_available"])
        self.assertEqual(result["http_status"], 403)
        self.assertIn("rotate GROQ_API_KEY", result["answer"])
        self.assertNotIn("secret-value", result["answer"])

    def test_success_response_is_read_only_contextual(self) -> None:
        captured = {}

        def post(url, payload, headers):
            captured["payload"] = payload
            self.assertIn("Application context JSON", payload["messages"][1]["content"])
            return {
                "choices": [
                    {"message": {"content": "Measured result only."}}
                ]
            }

        result = evaluate_question(
            "Why BUY?", self.context, api_key="test-key", post=post
        )
        self.assertTrue(result["ai_available"])
        self.assertEqual(result["answer"], "Measured result only.")
        self.assertIn('"can_modify_rules": false', captured["payload"]["messages"][1]["content"])

    def test_context_keeps_actual_metrics_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            outputs = Path(temp)
            (outputs / "scorecard.json").write_text(
                '{"strategy":{"total_return":-0.25,"sharpe_ratio":-0.5}}',
                encoding="utf-8",
            )
            context = build_ai_context(
                None,
                {"overall": "ERROR", "checks": []},
                {"equity": 100.0},
                outputs_dir=outputs,
            )
            self.assertEqual(
                context["historical_scorecard"]["strategy"]["total_return"], -0.25
            )
            self.assertTrue(
                context["scope"][
                    "historical_backtest_is_separate_from_paper_trading"
                ]
            )


if __name__ == "__main__":
    unittest.main()

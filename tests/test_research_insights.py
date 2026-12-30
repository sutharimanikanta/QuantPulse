from __future__ import annotations

import unittest

import pandas as pd

from src.research_insights import (
    PAGE_GUIDES,
    calculate_factor_diagnostics,
    factor_interpretation,
    learning_insights,
)


class ResearchInsightTests(unittest.TestCase):
    def test_factor_interpretation_uses_discrete_regime_states(self) -> None:
        self.assertIn("Neither", factor_interpretation("market_regime", 0.0))
        self.assertIn("Exactly one", factor_interpretation("market_regime", 0.5))
        self.assertIn("Both", factor_interpretation("market_regime", 1.0))
        self.assertIn("99.0%", factor_interpretation("trend_persistence", 0.99))
        self.assertIn("10.0%", factor_interpretation("overnight_drift", 0.10))

    def test_all_pages_have_complete_guides(self) -> None:
        required = {
            "what",
            "why",
            "how",
            "interpret",
            "look",
            "conclusion",
            "limitations",
        }
        for name, guide in PAGE_GUIDES.items():
            self.assertEqual(set(guide), required, name)
            self.assertTrue(all(guide.values()))

    def test_factor_diagnostics_are_descriptive_and_complete(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=80)
        market = pd.DataFrame(
            {"Close": pd.Series(range(100, 180), index=dates, dtype=float)},
            index=dates,
        )
        factors = pd.DataFrame(
            {
                "trend_persistence": pd.Series(range(80), index=dates) / 79,
                "market_regime": 1.0,
                "inverse_volatility": pd.Series(range(79, -1, -1), index=dates)
                / 79,
                "volume_accumulation": 0.5,
                "overnight_drift": 0.4,
            },
            index=dates,
        )
        result = calculate_factor_diagnostics(market, factors)
        self.assertEqual(set(result["factor"]), {
            "trend_persistence",
            "market_regime",
            "inverse_volatility",
            "volume_accumulation",
            "overnight_drift",
        })
        self.assertIn("ic_20d", result)

    def test_learning_insights_include_evidence_and_validation(self) -> None:
        result = learning_insights(
            pd.DataFrame(
                [
                    {
                        "factor": "trend_persistence",
                        "ic_20d": -0.1,
                    }
                ]
            ),
            {
                "strategy_return": -0.1,
                "benchmark_return": 0.5,
                "return_gap": -0.6,
                "exposure_pct": 0.2,
                "missed_market_return": 0.4,
                "exit_attribution": pd.DataFrame(),
            },
            [
                {"scenario": "baseline", "total_return": -0.1},
                {"scenario": "exclude_x", "total_return": -0.05},
            ],
            [
                {"round_trip_bps": 5, "total_return": -0.1},
                {"round_trip_bps": 50, "total_return": -0.15},
            ],
        )
        self.assertGreaterEqual(len(result), 4)
        for insight in result:
            self.assertTrue(insight["type"])
            self.assertTrue(insight["observation"])
            self.assertTrue(insight["evidence"])
            self.assertTrue(insight["validation"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

from src.data_loader import load_market_data
from src.monitoring import refresh_snapshot


class MonitoringTests(unittest.TestCase):
    def setUp(self) -> None:
        with open("config/strategy.yaml", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        self.root = Path(".")

    def test_offline_refresh_recalculates_factors_and_is_stale(self) -> None:
        snapshot = refresh_snapshot(
            self.config,
            root=self.root,
            offline=True,
            as_of=datetime(2026, 12, 27, 18, tzinfo=timezone.utc),
        )
        self.assertGreater(len(snapshot.factors), 1_000)
        self.assertEqual(len(snapshot.factors.columns), 5)
        self.assertIn(snapshot.decisions.loc[snapshot.latest_date, "action"], {
            "BUY",
            "SELL",
            "STAY OUT",
        })
        self.assertTrue(snapshot.stale)
        self.assertEqual(snapshot.source, "offline_cache")

    def test_provider_failure_falls_back_to_cache_with_warning(self) -> None:
        cached = load_market_data(
            self.config["symbol"],
            self.config["benchmark"],
            start=self.config["start_date"],
            offline=True,
            data_dir=self.root / "data",
            data_quality=self.config["data_quality"],
        )
        with patch(
            "src.monitoring.load_market_data",
            side_effect=[RuntimeError("provider unavailable"), cached],
        ) as loader:
            snapshot = refresh_snapshot(
                self.config,
                root=self.root,
                offline=False,
                as_of=datetime(2026, 12, 27, 18, tzinfo=timezone.utc),
            )
        self.assertEqual(loader.call_count, 2)
        self.assertEqual(snapshot.source, "cached_fallback")
        self.assertTrue(snapshot.stale)
        self.assertTrue(
            any("Provider refresh failed" in warning for warning in snapshot.warnings)
        )

    def test_missing_offline_cache_is_not_fabricated(self) -> None:
        with self.assertRaises(FileNotFoundError):
            refresh_snapshot(
                self.config,
                root=Path("missing-cache-directory"),
                offline=True,
                as_of=datetime(2026, 12, 27, 18, tzinfo=timezone.utc),
            )

    def test_incomplete_current_session_is_excluded(self) -> None:
        market, benchmark = load_market_data(
            self.config["symbol"],
            self.config["benchmark"],
            start=self.config["start_date"],
            offline=True,
            data_dir=self.root / "data",
            data_quality=self.config["data_quality"],
        )
        previous = market.iloc[-2:].copy()
        current = pd.Timestamp("2026-12-28")
        added = previous.iloc[-1:].copy()
        added.index = pd.DatetimeIndex([current])
        market_with_partial = pd.concat([market, added])
        benchmark_added = benchmark.iloc[-1:].copy()
        benchmark_added.index = pd.DatetimeIndex([current])
        benchmark_with_partial = pd.concat([benchmark, benchmark_added])
        with patch(
            "src.monitoring.load_market_data",
            return_value=(market_with_partial, benchmark_with_partial),
        ):
            snapshot = refresh_snapshot(
                self.config,
                root=self.root,
                offline=False,
                as_of=datetime(2026, 12, 28, 8, tzinfo=timezone.utc),
            )
        self.assertLess(snapshot.latest_date, pd.Timestamp("2026-12-28"))
        self.assertTrue(
            any("incomplete" in warning.lower() for warning in snapshot.warnings)
        )


if __name__ == "__main__":
    unittest.main()


from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml

from src.system_health import evaluate_health


class SystemHealthTests(unittest.TestCase):
    def setUp(self) -> None:
        with open("config/strategy.yaml", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        index = pd.bdate_range("2026-01-01", periods=3)
        market = pd.DataFrame(
            {
                "Open": [100.0, 101.0, 102.0],
                "High": [101.0, 102.0, 103.0],
                "Low": [99.0, 100.0, 101.0],
                "Close": [100.5, 101.5, 102.5],
                "Volume": [1_000.0, 1_100.0, 1_200.0],
            },
            index=index,
        )
        factors = pd.DataFrame(
            0.6,
            index=index,
            columns=[
                "trend_persistence",
                "market_regime",
                "inverse_volatility",
                "volume_accumulation",
                "overnight_drift",
            ],
        )
        decisions = pd.DataFrame(
            {"action": ["BUY"] * 3, "score": [0.6] * 3, "reason": ["test"] * 3},
            index=index,
        )
        self.snapshot = SimpleNamespace(
            market=market,
            factors=factors,
            decisions=decisions,
            latest_date=index[-1],
            source="yahoo_finance",
        )

    def test_healthy_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            result = evaluate_health(
                self.snapshot,
                self.config,
                paper_output_dir=temp,
                as_of=datetime(2026, 1, 7, tzinfo=timezone.utc),
            )
            self.assertEqual(result["overall"], "HEALTHY")

    def test_missing_snapshot_is_error(self) -> None:
        result = evaluate_health(None, self.config)
        self.assertEqual(result["overall"], "ERROR")

    def test_cached_stale_snapshot_is_warning(self) -> None:
        self.snapshot.source = "cached_fallback"
        result = evaluate_health(
            self.snapshot,
            self.config,
            as_of=datetime(2026, 1, 7, tzinfo=timezone.utc),
        )
        freshness = next(
            item for item in result["checks"] if item["name"] == "data_freshness"
        )
        self.assertEqual(freshness["status"], "WARNING")

    def test_offline_cache_matches_stale_warning(self) -> None:
        self.snapshot.source = "offline_cache"
        self.snapshot.stale = True
        result = evaluate_health(
            self.snapshot,
            self.config,
            as_of=datetime(2026, 1, 7, tzinfo=timezone.utc),
        )
        self.assertEqual(result["overall"], "WARNING")

    def test_very_old_cache_is_error(self) -> None:
        self.snapshot.source = "offline_cache"
        self.snapshot.stale = True
        result = evaluate_health(
            self.snapshot,
            self.config,
            as_of=datetime(2026, 1, 20, tzinfo=timezone.utc),
        )
        self.assertEqual(result["overall"], "ERROR")

    def test_invalid_ohlc_is_error(self) -> None:
        self.snapshot.market.iloc[-1, self.snapshot.market.columns.get_loc("High")] = 1.0
        result = evaluate_health(
            self.snapshot,
            self.config,
            as_of=datetime(2026, 1, 7, tzinfo=timezone.utc),
        )
        self.assertEqual(result["overall"], "ERROR")

    def test_duplicate_ledger_decisions_are_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            record = {"decision_id": "NIFTYBEES.NS|2026-01-06"}
            (path / "decision_history.jsonl").write_text(
                json.dumps(record) + "\n" + json.dumps(record) + "\n",
                encoding="utf-8",
            )
            result = evaluate_health(
                self.snapshot,
                self.config,
                paper_output_dir=path,
                as_of=datetime(2026, 1, 7, tzinfo=timezone.utc),
            )
            self.assertEqual(result["overall"], "ERROR")


if __name__ == "__main__":
    unittest.main()

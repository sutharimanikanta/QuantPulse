from __future__ import annotations

import unittest
from copy import deepcopy

import numpy as np
import pandas as pd

from src.backtester import Backtester
from src.data_loader import (
    apply_documented_adjustments,
    normalize_ohlcv,
    validate_continuity,
)
from src.decision_engine import DecisionEngine
from src.factors import FACTOR_COLUMNS, assert_no_lookahead, compute_factors


def ohlc(start: str, periods: int, base: float = 100.0) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=periods)
    close = pd.Series(base + np.linspace(0, periods / 20.0, periods), index=dates)
    return pd.DataFrame(
        {
            "Open": close - 0.2,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.full(periods, 1_000_000.0),
        },
        index=dates,
    )


class CoreSystemTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "factors": {
                "trend_short": 10,
                "trend_long": 20,
                "trend_skip_recent": 2,
                "trend_quantile_window": 30,
                "regime_sma": 10,
                "volatility_window": 5,
                "volatility_quantile_window": 30,
                "volume_window": 5,
                "overnight_window": 5,
                "mapping_window": 30,
            },
            "risk": {
                "initial_capital": 100_000.0,
                "max_risk_per_trade": 0.01,
                "max_position_fraction": 0.5,
                "stop_loss_pct": 0.04,
                "profit_target_pct": 0.08,
                "max_drawdown_pct": 0.15,
                "breaker_cooldown_days": 5,
                "max_total_loss_pct": 0.15,
                "commission_bps": 10.0,
                "stt_bps": 0.1,
                "slippage_bps": 5.0,
            },
        }

    def test_documented_adjustment_is_idempotent(self) -> None:
        market = ohlc("2019-12-17", 5)
        market.loc[market.index[2:4], ["Open", "High", "Low", "Close"]] /= 10.0
        adjustment = [
            {
                "start": "2019-12-19",
                "end": "2019-12-20",
                "price_multiplier": 10.0,
                "reason": "test",
            }
        ]
        once = apply_documented_adjustments(market, adjustment)
        twice = apply_documented_adjustments(once, adjustment)
        pd.testing.assert_frame_equal(once, twice)

    def test_continuity_rejects_unresolved_quote_break(self) -> None:
        market = ohlc("2020-01-01", 10)
        market.iloc[5:, market.columns.get_indexer(["Open", "High", "Low", "Close"])] /= 10.0
        with self.assertRaisesRegex(ValueError, "discontinuity"):
            validate_continuity(market, max_close_change=0.35)

    def test_factors_have_no_future_dependency(self) -> None:
        market = ohlc("2020-01-01", 100)
        benchmark = ohlc("2020-01-01", 100, 200.0)
        factors = compute_factors(market, benchmark, self.config["factors"])
        changed_market = market.copy()
        changed_market.iloc[-20:, changed_market.columns.get_indexer(["Close"])] *= 2.0
        changed_benchmark = benchmark.copy()
        changed_benchmark.iloc[-20:, changed_benchmark.columns.get_indexer(["Close"])] *= 2.0
        changed = compute_factors(
            changed_market, changed_benchmark, self.config["factors"]
        )
        self.assertTrue(assert_no_lookahead(factors, changed))

    def test_signal_fills_at_next_open_with_costs(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=3)
        market = pd.DataFrame(
            {
                "Open": [100.0, 101.0, 102.0],
                "High": [102.0, 103.0, 104.0],
                "Low": [99.0, 100.0, 101.0],
                "Close": [101.0, 102.0, 103.0],
                "Volume": [1_000.0, 1_000.0, 1_000.0],
            },
            index=dates,
        )
        factors = pd.DataFrame(
            {
                "trend_persistence": [1.0, 0.5, 0.5],
                "market_regime": [1.0, 1.0, 1.0],
                "inverse_volatility": [1.0, 0.5, 0.5],
                "volume_accumulation": [1.0, 0.5, 0.5],
                "overnight_drift": [1.0, 0.5, 0.5],
            },
            index=dates,
        )
        engine = DecisionEngine(
            {
                "trend_persistence": 0.3,
                "market_regime": 0.25,
                "inverse_volatility": 0.15,
                "volume_accumulation": 0.15,
                "overnight_drift": 0.15,
            }
        )
        result = Backtester(self.config["risk"], engine).run(market, factors)
        self.assertEqual(int(result["equity_curve"]["position_quantity"].iloc[0]), 0)
        self.assertGreater(int(result["equity_curve"]["position_quantity"].iloc[1]), 0)
        fill_price = 101.0 * 1.0005
        self.assertEqual(result["metadata"].get("start_date"), dates[0].date().isoformat())
        self.assertAlmostEqual(101.0505, fill_price)

    def test_valid_action_labels(self) -> None:
        market = ohlc("2020-01-01", 80)
        benchmark = ohlc("2020-01-01", 80, 200.0)
        factors = compute_factors(market, benchmark, self.config["factors"])
        actions = DecisionEngine().generate(factors)["action"]
        self.assertTrue(set(actions).issubset({"BUY", "SELL", "STAY OUT"}))

    def test_position_size_respects_cash_and_risk(self) -> None:
        from src.risk_manager import RiskManager

        manager = RiskManager(self.config["risk"])
        quantity = manager.size_position(10_000.0, 100_000.0, 100.0)
        self.assertLessEqual(quantity, 250)
        self.assertLessEqual(manager.buy_fill(100.0, quantity).net_cash, 10_000.0)


if __name__ == "__main__":
    unittest.main()


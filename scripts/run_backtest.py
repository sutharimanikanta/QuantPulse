#!/usr/bin/env python
"""Run one chronological strategy split and write standard reports."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtester import Backtester, chronological_split
from src.data_loader import load_market_data
from src.decision_engine import DecisionEngine, VALID_ACTIONS
from src.factors import compute_factors, assert_no_lookahead
from src.reporting import (
    calculate_metrics,
    create_scorecard,
    save_reports,
    target_attainment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dumroo five-factor backtest")
    parser.add_argument(
        "--split", choices=["train", "val", "test", "full"], default="full"
    )
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with (ROOT / "config" / "strategy.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    market, benchmark = load_market_data(
        config["symbol"],
        config["benchmark"],
        start=config.get("start_date"),
        end=config.get("end_date"),
        offline=args.offline,
        data_dir=ROOT / "data",
        data_quality=config.get("data_quality"),
    )
    factors = compute_factors(market, benchmark, config["factors"])

    # A future-only mutation must not alter any prior factor row.
    if len(market) > 40:
        future_market = market.copy()
        future_market.loc[future_market.index[-20:], "Close"] *= 2.0
        future_benchmark = benchmark.copy()
        future_benchmark.loc[future_benchmark.index[-20:], "Close"] *= 2.0
        changed_factors = compute_factors(
            future_market, future_benchmark, config["factors"]
        )
        assert assert_no_lookahead(factors, changed_factors)

    selected_market = chronological_split(market, args.split, config["splits"])
    selected_factors = factors.loc[selected_market.index]
    engine = DecisionEngine(
        config["weights"],
        buy_threshold=float(config["signals"]["buy_threshold"]),
        sell_threshold=float(config["signals"]["sell_threshold"]),
    )
    result = Backtester(config["risk"], engine, split=args.split).run(
        selected_market, selected_factors
    )
    equity = result["equity_curve"]
    trades = result["trades"]
    assert isinstance(equity, pd.DataFrame) and isinstance(trades, pd.DataFrame)
    assert not equity.empty
    assert set(equity["action"]).issubset(VALID_ACTIONS)
    metrics = calculate_metrics(
        equity,
        trades,
        periods_per_year=int(config["backtest"].get("periods_per_year", 252)),
    )
    save_reports(result, metrics, ROOT / "outputs")
    periods_per_year = int(config["backtest"].get("periods_per_year", 252))
    cost_bps = 2.0 * (
        float(config["risk"]["commission_bps"])
        + float(config["risk"]["stt_bps"])
        + float(config["risk"]["slippage_bps"])
    )
    scorecard = create_scorecard(
        result,
        selected_market,
        chronological_split(benchmark, args.split, config["splits"]),
        periods_per_year=periods_per_year,
        initial_capital=float(config["risk"]["initial_capital"]),
        total_cost_bps=cost_bps,
    )
    import json

    with (ROOT / "outputs" / "scorecard.json").open("w", encoding="utf-8") as handle:
        scorecard["target_attainment"] = target_attainment(
            scorecard["strategy"],
            float(config["signals"]["periodic_profit_target"]),
        )
        json.dump(scorecard, handle, indent=2, allow_nan=False)
    print(
        f"{args.split}: return={metrics['total_return']:.2%}, "
        f"sharpe={metrics['sharpe_ratio']:.2f}, trades={metrics['trade_count']}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()


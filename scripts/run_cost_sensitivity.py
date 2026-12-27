#!/usr/bin/env python
"""Report deterministic round-trip cost sensitivity without parameter tuning."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtester import Backtester, chronological_split
from src.data_loader import load_market_data
from src.decision_engine import DecisionEngine
from src.factors import compute_factors
from src.reporting import calculate_metrics


def main() -> None:
    with (ROOT / "config" / "strategy.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    market, benchmark = load_market_data(
        config["symbol"],
        config["benchmark"],
        start=config.get("start_date"),
        offline=True,
        data_dir=ROOT / "data",
        data_quality=config.get("data_quality"),
    )
    factors = compute_factors(market, benchmark, config["factors"])
    market = chronological_split(market, "val", config["splits"])
    factors = factors.loc[market.index]
    engine = DecisionEngine(
        config["weights"],
        config["signals"]["buy_threshold"],
        config["signals"]["sell_threshold"],
    )
    report = []
    for round_trip_bps in (5.0, 10.0, 20.0, 50.0):
        risk = copy.deepcopy(config["risk"])
        risk["commission_bps"] = round_trip_bps / 2.0
        risk["stt_bps"] = 0.0
        risk["slippage_bps"] = 0.0
        result = Backtester(risk, engine, split="val").run(market, factors)
        metrics = calculate_metrics(
            result["equity_curve"],
            result["trades"],
            periods_per_year=config["backtest"]["periods_per_year"],
        )
        report.append({"round_trip_bps": round_trip_bps, **metrics})
    (ROOT / "outputs").mkdir(exist_ok=True)
    with (ROOT / "outputs" / "cost_sensitivity.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()


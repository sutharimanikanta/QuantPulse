#!/usr/bin/env python
"""Run the locked validation leave-one-factor-out study."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ablation import run_ablation
from src.data_loader import load_market_data
from src.factors import compute_factors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dumroo factor ablation")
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
    report = run_ablation(market, factors, config, ROOT / "outputs")
    assert not report.empty
    print(report[["scenario", "total_return", "sharpe_ratio", "max_drawdown"]].to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()


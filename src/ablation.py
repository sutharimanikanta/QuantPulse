"""Leave-one-factor-out evaluation on validation data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .backtester import Backtester, chronological_split
from .decision_engine import DecisionEngine
from .factors import FACTOR_COLUMNS
from .reporting import calculate_metrics


def run_ablation(
    market: pd.DataFrame,
    factors: pd.DataFrame,
    config: dict[str, Any],
    output_dir: Path | str = Path("outputs"),
) -> pd.DataFrame:
    """Evaluate the baseline and every validation leave-one-factor-out variant."""
    validation_market = chronological_split(
        market, "val", config.get("splits", {})
    )
    validation_factors = factors.loc[validation_market.index]
    periods = int(config.get("backtest", {}).get("periods_per_year", 252))
    base_weights = {
        name: float(config["weights"].get(name, 0.0)) for name in FACTOR_COLUMNS
    }
    scenarios: dict[str, dict[str, Any]] = {
        "baseline": {"weights": base_weights, "regime_gate": True}
    }
    for excluded in FACTOR_COLUMNS:
        weights = dict(base_weights)
        weights[excluded] = 0.0
        scenarios[f"exclude_{excluded}_keep_gate"] = {
            "weights": weights,
            "regime_gate": True,
        }
    scenarios["keep_regime_score_remove_gate"] = {
        "weights": base_weights,
        "regime_gate": False,
    }

    rows: list[dict[str, Any]] = []
    for name, scenario in scenarios.items():
        engine = DecisionEngine(
            scenario["weights"],
            buy_threshold=float(config["signals"]["buy_threshold"]),
            sell_threshold=float(config["signals"]["sell_threshold"]),
            regime_gate=bool(scenario["regime_gate"]),
        )
        result = Backtester(config["risk"], engine, split="val").run(
            validation_market, validation_factors
        )
        trades = result["trades"]
        equity = result["equity_curve"]
        assert isinstance(trades, pd.DataFrame)
        assert isinstance(equity, pd.DataFrame)
        metrics = calculate_metrics(equity, trades, periods_per_year=periods)
        rows.append({"scenario": name, **metrics})

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame(rows)
    report.to_csv(output_dir / "ablation.csv", index=False)
    clean_rows = report.where(pd.notna(report), None).to_dict(orient="records")
    with (output_dir / "ablation.json").open("w", encoding="utf-8") as handle:
        json.dump(clean_rows, handle, indent=2)
    assert not report.empty and len(report) == len(FACTOR_COLUMNS) + 2
    return report


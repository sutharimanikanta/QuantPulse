"""Fixed-weight decision generation and explanations."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from .factors import FACTOR_COLUMNS

VALID_ACTIONS = {"BUY", "SELL", "STAY OUT"}
DEFAULT_WEIGHTS = {
    "trend_persistence": 0.30,
    "market_regime": 0.25,
    "inverse_volatility": 0.15,
    "volume_accumulation": 0.15,
    "overnight_drift": 0.15,
}


class DecisionEngine:
    def __init__(
        self,
        weights: Mapping[str, float] | None = None,
        buy_threshold: float = 0.58,
        sell_threshold: float = 0.42,
        regime_gate: bool = True,
    ) -> None:
        supplied = dict(DEFAULT_WEIGHTS if weights is None else weights)
        if set(supplied) - set(FACTOR_COLUMNS):
            raise ValueError("Weights contain unknown factor names.")
        self.weights = {name: float(supplied.get(name, 0.0)) for name in FACTOR_COLUMNS}
        weight_sum = sum(self.weights.values())
        if weight_sum <= 0:
            raise ValueError("At least one factor weight must be positive.")
        self.weights = {name: value / weight_sum for name, value in self.weights.items()}
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        self.regime_gate = regime_gate

    def score(self, factor_row: pd.Series) -> tuple[float, dict[str, float]]:
        if factor_row[FACTOR_COLUMNS].isna().any():
            return float("nan"), {name: float("nan") for name in FACTOR_COLUMNS}
        contributions = {
            name: float(factor_row[name]) * self.weights[name] for name in FACTOR_COLUMNS
        }
        return sum(contributions.values()), contributions

    def decide(self, factor_row: pd.Series) -> dict[str, object]:
        score, contributions = self.score(factor_row)
        if pd.isna(score):
            return {
                "action": "STAY OUT",
                "score": score,
                "reason": "insufficient history for all factors",
            }
        if self.regime_gate and float(factor_row["market_regime"]) <= 0.0:
            action = "STAY OUT"
            prefix = "regime gate closed"
        elif score >= self.buy_threshold:
            action = "BUY"
            prefix = "score above buy threshold"
        elif score <= self.sell_threshold:
            action = "SELL"
            prefix = "score below sell threshold"
        else:
            action = "STAY OUT"
            prefix = "score in neutral band"

        centred = {
            name: self.weights[name] * (float(factor_row[name]) - 0.5)
            for name in FACTOR_COLUMNS
        }
        ranked = sorted(centred.items(), key=lambda item: abs(item[1]), reverse=True)
        positive = next(
            ((name, value) for name, value in ranked if value > 0),
            None,
        )
        negative = next(
            ((name, value) for name, value in ranked if value < 0),
            None,
        )
        details = []
        if positive:
            details.append(f"+{positive[0]} {positive[1]:+.3f}")
        if negative:
            details.append(f"{negative[0]} {negative[1]:+.3f}")
        reason = prefix + (": " + ", ".join(details) if details else "")
        return {"action": action, "score": score, "reason": reason}

    def generate(self, factors: pd.DataFrame) -> pd.DataFrame:
        missing = set(FACTOR_COLUMNS) - set(factors.columns)
        if missing:
            raise ValueError(f"Factors are missing columns: {sorted(missing)}")
        decisions = [self.decide(factors.loc[date]) for date in factors.index]
        output = pd.DataFrame(decisions, index=factors.index)
        if not set(output["action"]).issubset(VALID_ACTIONS):
            raise AssertionError("Decision engine emitted an invalid action.")
        return output

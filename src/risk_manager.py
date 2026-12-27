"""Position sizing, transaction costs, and portfolio circuit breakers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Fill:
    price: float
    quantity: int
    gross: float
    costs: float
    net_cash: float


class RiskManager:
    def __init__(self, config: dict[str, Any]) -> None:
        self.initial_capital = float(config.get("initial_capital", 100_000.0))
        self.max_risk_fraction = float(config.get("max_risk_per_trade", 0.01))
        self.max_position_fraction = float(config.get("max_position_fraction", 1.0))
        self.stop_loss_pct = float(config.get("stop_loss_pct", 0.04))
        self.profit_target_pct = float(config.get("profit_target_pct", 0.08))
        self.max_drawdown_pct = float(config.get("max_drawdown_pct", 0.15))
        self.breaker_cooldown_days = int(config.get("breaker_cooldown_days", 21))
        self.max_total_loss_pct = float(config.get("max_total_loss_pct", 0.15))
        self.cost_bps = (
            float(config.get("commission_bps", 0.0))
            + float(config.get("stt_bps", 0.0))
        )
        self.slippage_bps = float(config.get("slippage_bps", 0.0))
        if self.stop_loss_pct <= 0:
            raise ValueError("stop_loss_pct must be positive.")
        if self.max_position_fraction <= 0:
            raise ValueError("max_position_fraction must be positive.")

    def size_position(self, cash: float, equity: float, entry_price: float) -> int:
        if min(cash, equity, entry_price) <= 0:
            return 0
        risk_budget = equity * self.max_risk_fraction
        per_share_risk = entry_price * self.stop_loss_pct
        risk_limited = math.floor(risk_budget / per_share_risk)
        allocation_limited = math.floor(
            equity * self.max_position_fraction / entry_price
        )
        cash_limited = math.floor(cash / (entry_price * (1.0 + self.cost_bps / 10_000.0)))
        return max(0, min(risk_limited, allocation_limited, cash_limited))

    def buy_fill(self, open_price: float, quantity: int) -> Fill:
        execution_price = open_price * (1.0 + self.slippage_bps / 10_000.0)
        gross = execution_price * quantity
        costs = gross * self.cost_bps / 10_000.0
        return Fill(execution_price, quantity, gross, costs, gross + costs)

    def sell_fill(self, reference_price: float, quantity: int) -> Fill:
        execution_price = reference_price * (1.0 - self.slippage_bps / 10_000.0)
        gross = execution_price * quantity
        costs = gross * self.cost_bps / 10_000.0
        return Fill(execution_price, quantity, gross, costs, gross - costs)

    def stop_price(self, entry_price: float) -> float:
        return entry_price * (1.0 - self.stop_loss_pct)

    def target_price(self, entry_price: float) -> float:
        return entry_price * (1.0 + self.profit_target_pct)

    def circuit_breaker(self, equity: float, peak_equity: float) -> bool:
        if peak_equity <= 0:
            return False
        return (peak_equity - equity) / peak_equity >= self.max_drawdown_pct

    def overall_loss_limit_hit(self, equity: float) -> bool:
        return equity <= self.initial_capital * (1.0 - self.max_total_loss_pct)


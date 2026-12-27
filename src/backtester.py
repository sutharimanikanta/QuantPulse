"""Chronological, long-only, next-open backtesting engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .decision_engine import DecisionEngine
from .risk_manager import RiskManager


@dataclass
class Position:
    quantity: int
    entry_date: pd.Timestamp
    entry_price: float
    entry_costs: float
    entry_signal_score: float
    entry_reason: str


def chronological_split(
    frame: pd.DataFrame,
    split: str,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Return a non-overlapping chronological train/validation/test slice."""
    split = "val" if split == "validation" else split
    if split == "full":
        return frame.copy()
    train_fraction = float(config.get("train", 0.60))
    validation_fraction = float(config.get("validation", 0.20))
    test_fraction = float(config.get("test", 0.20))
    if abs(train_fraction + validation_fraction + test_fraction - 1.0) > 1e-9:
        raise ValueError("Chronological split fractions must sum to 1.")
    train_end = int(len(frame) * train_fraction)
    validation_end = train_end + int(len(frame) * validation_fraction)
    indices = {
        "train": (0, train_end),
        "val": (train_end, validation_end),
        "test": (validation_end, len(frame)),
    }
    if split not in indices:
        raise ValueError("split must be train, val, test, or full.")
    start, stop = indices[split]
    return frame.iloc[start:stop].copy()


class Backtester:
    def __init__(
        self,
        risk_config: dict[str, Any],
        engine: DecisionEngine,
        *,
        split: str = "full",
    ) -> None:
        self.risk = RiskManager(risk_config)
        self.engine = engine
        self.split = split

    def run(
        self,
        market: pd.DataFrame,
        factors: pd.DataFrame,
    ) -> dict[str, pd.DataFrame | dict[str, float | str | bool]]:
        dates = market.index.intersection(factors.index)
        if len(dates) < 2:
            raise ValueError("A backtest needs at least two common market/factor dates.")
        market = market.loc[dates]
        factors = factors.loc[dates]
        decisions = self.engine.generate(factors)

        cash = self.risk.initial_capital
        peak_equity = self.risk.initial_capital
        position: Position | None = None
        pending_action: str | None = None
        pending_reason = ""
        pending_score = float("nan")
        breaker_active = False
        breaker_cooldown_remaining = 0
        breaker_ever_triggered = False
        overall_loss_stop = False
        trades: list[dict[str, Any]] = []
        equity_rows: list[dict[str, Any]] = []

        def close_position(
            date: pd.Timestamp,
            reference_price: float,
            exit_reason: str,
        ) -> None:
            nonlocal cash, position
            if position is None:
                return
            fill = self.risk.sell_fill(reference_price, position.quantity)
            cash += fill.net_cash
            gross_entry = position.entry_price * position.quantity
            gross_exit = fill.gross
            net_pnl = fill.net_cash - gross_entry - position.entry_costs
            trades.append(
                {
                    "entry_date": position.entry_date,
                    "exit_date": date,
                    "quantity": position.quantity,
                    "entry_price": position.entry_price,
                    "exit_price": fill.price,
                    "gross_pnl": gross_exit - gross_entry,
                    "costs": position.entry_costs + fill.costs,
                    "net_pnl": net_pnl,
                    "return_pct": net_pnl / (gross_entry + position.entry_costs),
                    "entry_score": position.entry_signal_score,
                    "entry_reason": position.entry_reason,
                    "exit_reason": exit_reason,
                }
            )
            position = None

        for date in dates:
            row = market.loc[date]
            prior_pending_action = pending_action
            prior_pending_reason = pending_reason
            prior_pending_score = pending_score
            pending_action = None

            if breaker_active and position is None and not overall_loss_stop:
                if breaker_cooldown_remaining > 0:
                    breaker_cooldown_remaining -= 1
                else:
                    breaker_active = False
                    peak_equity = cash

            if prior_pending_action == "BUY" and position is None and not breaker_active:
                provisional_price = row["Open"] * (
                    1.0 + self.risk.slippage_bps / 10_000.0
                )
                current_equity = cash
                quantity = self.risk.size_position(cash, current_equity, provisional_price)
                if quantity:
                    fill = self.risk.buy_fill(row["Open"], quantity)
                    if fill.net_cash <= cash:
                        cash -= fill.net_cash
                        position = Position(
                            quantity=quantity,
                            entry_date=date,
                            entry_price=fill.price,
                            entry_costs=fill.costs,
                            entry_signal_score=prior_pending_score,
                            entry_reason=prior_pending_reason,
                        )
            elif prior_pending_action == "SELL" and position is not None:
                close_position(date, row["Open"], "signal_exit")

            if position is not None:
                stop = self.risk.stop_price(position.entry_price)
                target = self.risk.target_price(position.entry_price)
                if row["Open"] <= stop:
                    close_position(date, row["Open"], "stop_loss_gap")
                elif row["Open"] >= target:
                    close_position(date, row["Open"], "profit_target_gap")
                elif row["Low"] <= stop:
                    close_position(date, stop, "stop_loss")
                elif row["High"] >= target:
                    close_position(date, target, "profit_target")

            equity = cash + (position.quantity * row["Close"] if position else 0.0)
            peak_equity = max(peak_equity, equity)
            drawdown = (peak_equity - equity) / peak_equity
            if self.risk.overall_loss_limit_hit(equity):
                overall_loss_stop = True
                breaker_active = True
                breaker_cooldown_remaining = 0
                if position is not None:
                    pending_action = "SELL"
                    pending_reason = "overall loss limit"
            elif not breaker_active and self.risk.circuit_breaker(equity, peak_equity):
                breaker_active = True
                breaker_ever_triggered = True
                breaker_cooldown_remaining = self.risk.breaker_cooldown_days
                if position is not None:
                    pending_action = "SELL"
                    pending_reason = "max drawdown circuit breaker"

            decision = decisions.loc[date]
            if not breaker_active:
                action = str(decision["action"])
                if action == "BUY" and position is None:
                    pending_action = "BUY"
                elif action == "SELL" and position is not None:
                    pending_action = "SELL"
                pending_reason = str(decision["reason"])
                pending_score = float(decision["score"]) if pd.notna(decision["score"]) else float("nan")

            equity_rows.append(
                {
                    "date": date,
                    "equity": equity,
                    "cash": cash,
                    "position_quantity": position.quantity if position else 0,
                    "drawdown": drawdown,
                    "action": decision["action"],
                    "score": decision["score"],
                    "reason": decision["reason"],
                    "circuit_breaker": breaker_active,
                    "breaker_cooldown_remaining": breaker_cooldown_remaining,
                    "overall_loss_stop": overall_loss_stop,
                }
            )

        trades_frame = pd.DataFrame(trades)
        if trades_frame.empty:
            trades_frame = pd.DataFrame(
                columns=[
                    "entry_date",
                    "exit_date",
                    "quantity",
                    "entry_price",
                    "exit_price",
                    "gross_pnl",
                    "costs",
                    "net_pnl",
                    "return_pct",
                    "entry_score",
                    "entry_reason",
                    "exit_reason",
                ]
            )
        equity_frame = pd.DataFrame(equity_rows).set_index("date")
        metadata: dict[str, float | str | bool] = {
            "split": self.split,
            "start_date": str(dates[0].date()),
            "end_date": str(dates[-1].date()),
            "initial_capital": self.risk.initial_capital,
            "final_equity": float(equity_frame["equity"].iloc[-1]),
            "circuit_breaker_triggered": breaker_ever_triggered,
            "overall_loss_stop": overall_loss_stop,
            "open_position_at_end": position is not None,
        }
        return {"trades": trades_frame, "equity_curve": equity_frame, "metadata": metadata}

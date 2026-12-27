"""Persistent, broker-free paper trading built on the existing risk model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .monitoring import decision_record, read_decision_history
from .risk_manager import RiskManager


class PaperLedger:
    def __init__(
        self,
        risk_config: dict[str, Any],
        output_dir: Path | str = Path("outputs/paper"),
    ) -> None:
        self.risk = RiskManager(risk_config)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.output_dir / "portfolio_state.json"
        self.state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            with self.state_path.open(encoding="utf-8") as handle:
                state = json.load(handle)
            required = {
                "cash",
                "position",
                "pending",
                "last_processed_session",
                "peak_equity",
                "realized_pnl",
            }
            missing = required - set(state)
            if missing:
                raise ValueError(f"Paper state is missing fields: {sorted(missing)}")
            return state
        return {
            "cash": self.risk.initial_capital,
            "position": None,
            "pending": None,
            "last_processed_session": None,
            "peak_equity": self.risk.initial_capital,
            "realized_pnl": 0.0,
            "overall_loss_stop": False,
            "breaker_active": False,
            "breaker_sessions_remaining": 0,
        }

    def save(self) -> None:
        with self.state_path.open("w", encoding="utf-8") as handle:
            json.dump(self.state, handle, indent=2, allow_nan=False)

    def _append_trade(self, trade: dict[str, Any]) -> None:
        path = self.output_dir / "paper_trades.csv"
        frame = pd.DataFrame([trade])
        frame.to_csv(path, mode="a", header=not path.exists(), index=False)

    def _append_equity(self, row: dict[str, Any]) -> None:
        path = self.output_dir / "paper_equity.csv"
        frame = pd.DataFrame([row])
        frame.to_csv(path, mode="a", header=not path.exists(), index=False)

    def _append_outcome(self, row: dict[str, Any]) -> None:
        path = self.output_dir / "decision_outcomes.csv"
        frame = pd.DataFrame([row])
        frame.to_csv(path, mode="a", header=not path.exists(), index=False)

    def initialize(
        self,
        snapshot: Any,
        config: dict[str, Any],
    ) -> bool:
        """Bootstrap paper monitoring on today's completed candle without a fill."""
        if self.state["last_processed_session"] is not None:
            return False
        from .monitoring import append_decision_once

        record = decision_record(snapshot, config)
        added = append_decision_once(record, self.output_dir)
        self.state["pending"] = record
        self.state["last_processed_session"] = record["trading_session"]
        self.state["peak_equity"] = self.risk.initial_capital
        self._append_equity(
            {
                "trading_session": record["trading_session"],
                "equity": self.risk.initial_capital,
                "cash": self.risk.initial_capital,
                "position_quantity": 0,
                "drawdown": 0.0,
                "action": record["action"],
                "breaker_active": False,
            }
        )
        self.save()
        return added

    def process_session(
        self,
        session_date: pd.Timestamp,
        market_row: pd.Series,
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute the prior close signal at this session's open, then queue today."""
        if self.state["last_processed_session"] is None:
            raise RuntimeError("Initialize the paper ledger before processing a session.")
        session = session_date.date().isoformat()
        if session <= str(self.state["last_processed_session"]):
            return {"processed": False, "reason": "duplicate_or_older_session"}

        cash = float(self.state["cash"])
        position = self.state["position"]
        pending = self.state["pending"]
        previous_peak = float(self.state["peak_equity"])
        breaker_active = bool(self.state.get("breaker_active", False))
        overall_loss_stop = bool(self.state.get("overall_loss_stop", False))
        cooldown = int(self.state.get("breaker_sessions_remaining", 0))
        from .monitoring import append_decision_once

        append_decision_once(record, self.output_dir)
        if pending:
            prior_close = float(pending.get("market_input", {}).get("Close", 0.0))
            current_close = float(market_row["Close"])
            forward_return = (
                current_close / prior_close - 1.0 if prior_close > 0 else None
            )
            self._append_outcome(
                {
                    "decision_id": pending["decision_id"],
                    "action": pending["action"],
                    "signal_session": pending["trading_session"],
                    "outcome_session": session,
                    "signal_close": prior_close or None,
                    "next_open": float(market_row["Open"]),
                    "outcome_close": current_close,
                    "close_to_close_return": forward_return,
                }
            )

        if breaker_active and position is None and not overall_loss_stop:
            cooldown -= 1
            if cooldown <= 0:
                breaker_active = False
                previous_peak = cash
            else:
                self.state["breaker_sessions_remaining"] = cooldown

        def close_position(reference_price: float, reason: str) -> None:
            nonlocal cash, position
            if position is None:
                return
            fill = self.risk.sell_fill(reference_price, int(position["quantity"]))
            cash += fill.net_cash
            net_pnl = (
                fill.net_cash
                - float(position["entry_price"]) * int(position["quantity"])
                - float(position["entry_costs"])
            )
            self.state["realized_pnl"] = float(self.state["realized_pnl"]) + net_pnl
            self._append_trade(
                {
                    "symbol": record["symbol"],
                    "entry_decision_id": position["decision_id"],
                    "entry_date": position["entry_date"],
                    "exit_date": session,
                    "quantity": position["quantity"],
                    "entry_price": position["entry_price"],
                    "exit_price": fill.price,
                    "costs": float(position["entry_costs"]) + fill.costs,
                    "net_pnl": net_pnl,
                    "return_pct": net_pnl
                    / (
                        float(position["entry_price"]) * int(position["quantity"])
                        + float(position["entry_costs"])
                    ),
                    "exit_reason": reason,
                }
            )
            position = None

        if (
            pending
            and pending["action"] == "BUY"
            and position is None
            and not breaker_active
            and not overall_loss_stop
        ):
            fill_price_estimate = float(market_row["Open"]) * (
                1.0 + self.risk.slippage_bps / 10_000.0
            )
            quantity = self.risk.size_position(
                cash, cash, fill_price_estimate
            )
            if quantity:
                fill = self.risk.buy_fill(float(market_row["Open"]), quantity)
                if fill.net_cash <= cash:
                    cash -= fill.net_cash
                    position = {
                        "decision_id": pending["decision_id"],
                        "entry_date": session,
                        "quantity": quantity,
                        "entry_price": fill.price,
                        "entry_costs": fill.costs,
                        "entry_score": pending["score"],
                        "entry_reason": pending["reason"],
                    }
        elif pending and pending["action"] == "SELL" and position is not None:
            close_position(float(market_row["Open"]), "signal_exit")

        if position is not None:
            stop = self.risk.stop_price(float(position["entry_price"]))
            target = self.risk.target_price(float(position["entry_price"]))
            if float(market_row["Open"]) <= stop:
                close_position(float(market_row["Open"]), "stop_loss_gap")
            elif float(market_row["Open"]) >= target:
                close_position(float(market_row["Open"]), "profit_target_gap")
            elif float(market_row["Low"]) <= stop:
                close_position(stop, "stop_loss")
            elif float(market_row["High"]) >= target:
                close_position(target, "profit_target")

        equity = cash + (
            int(position["quantity"]) * float(market_row["Close"])
            if position is not None
            else 0.0
        )
        peak = max(previous_peak, equity)
        drawdown = (peak - equity) / peak if peak else 0.0
        overall_loss_stop = (
            overall_loss_stop or self.risk.overall_loss_limit_hit(equity)
        )
        breaker_was_active = breaker_active
        breaker_newly_triggered = (
            not breaker_active and self.risk.circuit_breaker(equity, peak)
        )
        breaker_active = breaker_active or breaker_newly_triggered
        if overall_loss_stop:
            breaker_active = True
        next_pending = None if breaker_active else record
        if position is not None and breaker_active:
            next_pending = {
                **record,
                "action": "SELL",
                "reason": (
                    "overall loss limit"
                    if overall_loss_stop
                    else "max drawdown circuit breaker"
                ),
            }

        self.state.update(
            {
                "cash": cash,
                "position": position,
                "pending": next_pending,
                "last_processed_session": session,
                "peak_equity": peak,
                "overall_loss_stop": overall_loss_stop,
                "breaker_active": breaker_active,
                "breaker_sessions_remaining": (
                    self.risk.breaker_cooldown_days
                    if breaker_newly_triggered and not overall_loss_stop
                    else cooldown
                    if breaker_was_active and breaker_active and not overall_loss_stop
                    else 0
                ),
            }
        )
        self._append_equity(
            {
                "trading_session": session,
                "equity": equity,
                "cash": cash,
                "position_quantity": int(position["quantity"]) if position else 0,
                "drawdown": drawdown,
                "action": record["action"],
                "breaker_active": breaker_active,
            }
        )
        self.save()
        return {"processed": True, "equity": equity, "drawdown": drawdown}

    def summary(self, latest_close: float | None = None) -> dict[str, Any]:
        position = self.state["position"]
        unrealized_pnl = 0.0
        if position is not None and latest_close is not None:
            unrealized_pnl = (
                latest_close - float(position["entry_price"])
            ) * int(position["quantity"])
        cash = float(self.state["cash"])
        market_value = (
            float(latest_close) * int(position["quantity"])
            if position is not None and latest_close is not None
            else 0.0
        )
        equity = cash + market_value
        return {
            "equity": equity,
            "cash": cash,
            "market_value": market_value,
            "unrealized_pnl": unrealized_pnl,
            "realized_pnl": float(self.state["realized_pnl"]),
            "position": position,
            "last_processed_session": self.state["last_processed_session"],
            "overall_loss_stop": bool(self.state["overall_loss_stop"]),
            "breaker_active": bool(self.state["breaker_active"]),
        }

    def decision_history(self) -> list[dict[str, Any]]:
        return read_decision_history(self.output_dir)

    def trades(self) -> pd.DataFrame:
        path = self.output_dir / "paper_trades.csv"
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path, parse_dates=["entry_date", "exit_date"])

    def equity_history(self) -> pd.DataFrame:
        path = self.output_dir / "paper_equity.csv"
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path, parse_dates=["trading_session"])

    def decision_outcomes(self) -> pd.DataFrame:
        path = self.output_dir / "decision_outcomes.csv"
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(
            path, parse_dates=["signal_session", "outcome_session"]
        )


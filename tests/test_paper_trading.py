from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.monitoring import append_decision_once
from src.paper_trading import PaperLedger


class PaperTradingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.risk = {
            "initial_capital": 10_000.0,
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
        }

    @staticmethod
    def record(session: str, action: str) -> dict:
        return {
            "decision_id": f"NIFTYBEES.NS|{session}",
            "symbol": "NIFTYBEES.NS",
            "trading_session": session,
            "generated_at": f"{session}T18:00:00+00:00",
            "action": action,
            "score": 0.8 if action == "BUY" else 0.3,
            "reason": "test",
            "stale": False,
        }

    def test_duplicate_decision_is_prevented(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            record = self.record("2026-01-02", "BUY")
            self.assertTrue(append_decision_once(record, output))
            self.assertFalse(append_decision_once(record, output))
            lines = (output / "decision_history.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 1)

    def test_next_open_fill_and_realized_pnl(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            ledger = PaperLedger(self.risk, output)
            first = self.record("2026-01-02", "BUY")
            ledger.state["last_processed_session"] = first["trading_session"]
            ledger.state["pending"] = first
            ledger.state["peak_equity"] = 10_000.0
            append_decision_once(first, output)
            ledger.save()

            row = pd.Series(
                {"Open": 100.0, "High": 102.0, "Low": 99.0, "Close": 101.0}
            )
            second = self.record("2026-01-05", "SELL")
            outcome = ledger.process_session(pd.Timestamp("2026-01-05"), row, second)
            self.assertTrue(outcome["processed"])
            self.assertIsNotNone(ledger.state["position"])
            entry_price = ledger.state["position"]["entry_price"]
            self.assertAlmostEqual(entry_price, 100.05)

            exit_row = pd.Series(
                {"Open": 104.0, "High": 105.0, "Low": 103.0, "Close": 104.5}
            )
            third = self.record("2026-01-06", "STAY OUT")
            ledger.process_session(pd.Timestamp("2026-01-06"), exit_row, third)
            trades = ledger.trades()
            self.assertEqual(len(trades), 1)
            self.assertEqual(trades.iloc[0]["exit_reason"], "signal_exit")
            self.assertGreater(trades.iloc[0]["net_pnl"], 0)
            outcomes = ledger.decision_outcomes()
            self.assertEqual(len(outcomes), 2)
            self.assertTrue(pd.isna(outcomes.iloc[0]["close_to_close_return"]))

    def test_duplicate_session_does_not_reprocess(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            ledger = PaperLedger(self.risk, output)
            first = self.record("2026-01-02", "STAY OUT")
            ledger.state["last_processed_session"] = "2026-01-02"
            ledger.state["pending"] = first
            ledger.save()
            result = ledger.process_session(
                pd.Timestamp("2026-01-02"),
                pd.Series({"Open": 1, "High": 1, "Low": 1, "Close": 1}),
                first,
            )
            self.assertFalse(result["processed"])
            self.assertEqual(result["reason"], "duplicate_or_older_session")

    def test_corrupt_state_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            (output / "portfolio_state.json").write_text(
                json.dumps({"cash": 100}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "missing fields"):
                PaperLedger(self.risk, output)


if __name__ == "__main__":
    unittest.main()

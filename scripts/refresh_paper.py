#!/usr/bin/env python
"""Refresh latest daily data and advance the separate paper-trading ledger."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.monitoring import append_decision_once, decision_record, refresh_snapshot
from src.paper_trading import PaperLedger


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh daily paper trading")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    with (ROOT / "config" / "strategy.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    snapshot = refresh_snapshot(config, root=ROOT, offline=args.offline)
    ledger = PaperLedger(config["risk"], ROOT / "outputs" / "paper")
    initialized = ledger.initialize(snapshot, config)
    record = decision_record(snapshot, config)
    processed = {"processed": False, "reason": "already_current"}
    if not initialized:
        processed = ledger.process_session(
            snapshot.latest_date, snapshot.market.loc[snapshot.latest_date], record
        )
    elif not append_decision_once(record, ROOT / "outputs" / "paper"):
        processed = {"processed": False, "reason": "decision_already_recorded"}
    print(
        json.dumps(
            {
                "latest_date": snapshot.latest_date.date().isoformat(),
                "source": snapshot.source,
                "stale": snapshot.stale,
                "action": record["action"],
                "paper": ledger.summary(float(snapshot.market.loc[snapshot.latest_date, "Close"])),
                "execution": processed,
                "warnings": snapshot.warnings,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()


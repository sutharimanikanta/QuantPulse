"""Latest completed-daily monitoring without changing the trading engine."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from .data_loader import load_market_data, normalize_ohlcv, validate_continuity
from .decision_engine import DecisionEngine
from .factors import FACTOR_COLUMNS, compute_factors


@dataclass(frozen=True)
class MarketSnapshot:
    market: pd.DataFrame
    benchmark: pd.DataFrame
    factors: pd.DataFrame
    decisions: pd.DataFrame
    latest_date: pd.Timestamp
    source: str
    stale: bool
    fetched_at: str
    input_reference: str
    warnings: tuple[str, ...]


def _input_reference(market_row: pd.Series, benchmark_row: pd.Series) -> str:
    payload = {
        "market": {
            name: float(value)
            for name, value in market_row.items()
            if pd.notna(value)
        },
        "benchmark": {
            name: float(value)
            for name, value in benchmark_row.items()
            if pd.notna(value)
        },
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def refresh_snapshot(
    config: dict[str, Any],
    *,
    root: Path | str = Path("."),
    offline: bool = False,
    as_of: datetime | None = None,
) -> MarketSnapshot:
    """Refresh latest completed daily data, preferring the provider unless offline."""
    root = Path(root)
    now = (as_of or datetime.now(timezone.utc)).astimezone(timezone.utc)
    warnings: list[str] = []
    source = "offline_cache" if offline else "yahoo_finance"
    try:
        market, benchmark = load_market_data(
            config["symbol"],
            config["benchmark"],
            start=config.get("start_date"),
            offline=offline,
            data_dir=root / "data",
            data_quality=config.get("data_quality"),
        )
    except Exception as exc:
        if offline:
            raise
        warnings.append(f"Provider refresh failed: {type(exc).__name__}: {exc}")
        market, benchmark = load_market_data(
            config["symbol"],
            config["benchmark"],
            start=config.get("start_date"),
            offline=True,
            data_dir=root / "data",
            data_quality=config.get("data_quality"),
        )
        source = "cached_fallback"

    market = normalize_ohlcv(market)
    benchmark = normalize_ohlcv(benchmark)
    india_now = now.astimezone(ZoneInfo("Asia/Kolkata"))
    cutoff = int(
        config.get("monitoring", {}).get("completed_day_cutoff_hour", 16)
    )
    if india_now.hour < cutoff:
        completed = market.index < pd.Timestamp(india_now.date())
        market = market.loc[completed]
        benchmark = benchmark.loc[benchmark.index < pd.Timestamp(india_now.date())]
        warnings.append(
            "Today's exchange session is incomplete and was excluded from the "
            "completed-daily snapshot."
        )
    if market.empty or benchmark.empty:
        raise RuntimeError("No completed daily candle is available.")
    validate_continuity(
        market,
        max_close_change=float(config.get("data_quality", {}).get(
            "max_close_change", 0.35
        )),
    )
    factors = compute_factors(market, benchmark, config["factors"])
    engine = DecisionEngine(
        config["weights"],
        float(config["signals"]["buy_threshold"]),
        float(config["signals"]["sell_threshold"]),
    )
    decisions = engine.generate(factors)
    latest_date = factors.dropna().index.max()
    if pd.isna(latest_date):
        raise RuntimeError("No complete factor observation is available.")
    stale_days = max(0, (now.date() - latest_date.date()).days)
    stale = stale_days > 3 or source != "yahoo_finance"
    if stale:
        warnings.append(
            f"Latest completed candle is stale by {stale_days} calendar days."
        )
    return MarketSnapshot(
        market=market,
        benchmark=benchmark,
        factors=factors,
        decisions=decisions,
        latest_date=pd.Timestamp(latest_date),
        source=source,
        stale=stale,
        fetched_at=now.isoformat(),
        input_reference=_input_reference(
            market.loc[latest_date], benchmark.loc[latest_date]
        ),
        warnings=tuple(warnings),
    )


def decision_record(
    snapshot: MarketSnapshot,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Build a JSON-safe latest decision record with factor inputs."""
    date = snapshot.latest_date
    factor_row = snapshot.factors.loc[date]
    decision = snapshot.decisions.loc[date]
    contribution = {
        name: float(factor_row[name]) * float(config["weights"][name])
        for name in FACTOR_COLUMNS
    }
    return {
        "decision_id": f"{config['symbol']}|{date.date().isoformat()}",
        "symbol": config["symbol"],
        "trading_session": date.date().isoformat(),
        "generated_at": snapshot.fetched_at,
        "source": snapshot.source,
        "stale": bool(snapshot.stale),
        "input_reference": snapshot.input_reference,
        "market_input": {
            name: float(value)
            for name, value in snapshot.market.loc[date].items()
            if pd.notna(value)
        },
        "benchmark_close": float(snapshot.benchmark.loc[date, "Close"]),
        "factors": {
            name: float(factor_row[name]) for name in FACTOR_COLUMNS
        },
        "weighted_contribution": contribution,
        "action": str(decision["action"]),
        "score": float(decision["score"]) if pd.notna(decision["score"]) else None,
        "reason": str(decision["reason"]),
    }


def append_decision_once(
    record: dict[str, Any],
    output_dir: Path | str = Path("outputs/paper"),
) -> bool:
    """Append a decision once per instrument/session, returning whether added."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "decision_history.jsonl"
    existing_ids: set[str] = set()
    if history_path.exists():
        with history_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    existing_ids.add(str(json.loads(line)["decision_id"]))
    if record["decision_id"] in existing_ids:
        return False
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    return True


def read_decision_history(
    output_dir: Path | str = Path("outputs/paper"),
) -> list[dict[str, Any]]:
    path = Path(output_dir) / "decision_history.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


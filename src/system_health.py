"""Deterministic application-health checks for the research platform."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .factors import FACTOR_COLUMNS

LEVEL_RANK = {"HEALTHY": 0, "WARNING": 1, "ERROR": 2}


def check(
    name: str,
    status: str,
    explanation: str,
    **details: Any,
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "explanation": explanation,
        **details,
    }


def evaluate_health(
    snapshot: Any | None,
    config: dict[str, Any],
    *,
    paper_output_dir: Path | str = Path("outputs/paper"),
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """Return structured health without relying on an LLM."""
    now = (as_of or datetime.now(timezone.utc)).date()
    checks: list[dict[str, Any]] = []
    if snapshot is None:
        checks.append(check("data_availability", "ERROR", "No market snapshot is available."))
        overall = "ERROR"
        return {"overall": overall, "checks": checks, "as_of": now.isoformat()}

    latest_date = snapshot.latest_date.date()
    age_days = max(0, (now - latest_date).days)
    stale_limit = int(config.get("monitoring", {}).get("freshness_days", 3))
    error_limit = int(
        config.get("monitoring", {}).get("stale_error_days", 10)
    )
    if snapshot.source.startswith("cached") or snapshot.source == "offline_cache":
        status = "WARNING" if age_days <= error_limit else "ERROR"
        explanation = (
            f"Provider refresh is unavailable; cached data from {latest_date} is displayed."
        )
    elif bool(getattr(snapshot, "stale", False)) or age_days > stale_limit:
        status = "ERROR" if age_days > error_limit else "WARNING"
        explanation = f"Latest completed candle is {age_days} calendar days old."
    else:
        status = "HEALTHY"
        explanation = f"Latest completed candle is {age_days} calendar days old."
    checks.append(
        check(
            "data_freshness",
            status,
            explanation,
            latest_date=latest_date.isoformat(),
            age_days=age_days,
            source=snapshot.source,
        )
    )

    market = snapshot.market
    invalid_ohlc = (
        market[["Open", "High", "Low", "Close"]].isna().any(axis=1)
        | market[["Open", "High", "Low", "Close"]].le(0).any(axis=1)
        | (market["High"] < market[["Open", "Close", "Low"]].max(axis=1))
        | (market["Low"] > market[["Open", "Close", "High"]].min(axis=1))
    )
    duplicates = int(market.index.duplicated().sum())
    if invalid_ohlc.any() or duplicates:
        checks.append(
            check(
                "ohlc_consistency",
                "ERROR",
                "OHLC validation found missing/non-positive/inconsistent or duplicate rows.",
                invalid_rows=int(invalid_ohlc.sum()),
                duplicate_rows=duplicates,
            )
        )
    else:
        checks.append(
            check(
                "ohlc_consistency",
                "HEALTHY",
                "All loaded OHLC rows satisfy positivity, ordering and uniqueness checks.",
                rows=len(market),
            )
        )

    factors = snapshot.factors.loc[snapshot.latest_date, FACTOR_COLUMNS]
    if factors.isna().any():
        checks.append(
            check(
                "factor_calculation",
                "ERROR",
                "Latest factor row contains missing values.",
                missing=factors[factors.isna()].index.tolist(),
            )
        )
    else:
        checks.append(
            check(
                "factor_calculation",
                "HEALTHY",
                "All five latest factor scores are available.",
            )
        )

    latest_decision = snapshot.decisions.loc[snapshot.latest_date]
    decision_valid = str(latest_decision["action"]) in {
        "BUY",
        "SELL",
        "STAY OUT",
    }
    checks.append(
        check(
            "decision_generation",
            "HEALTHY" if decision_valid else "ERROR",
            "Latest decision label is valid."
            if decision_valid
            else "Latest decision label is not recognized.",
            action=str(latest_decision["action"]),
            score=(
                float(latest_decision["score"])
                if pd.notna(latest_decision["score"])
                else None
            ),
        )
    )

    paper_dir = Path(paper_output_dir)
    history_path = paper_dir / "decision_history.jsonl"
    state_path = paper_dir / "portfolio_state.json"
    issues: list[str] = []
    decision_ids: list[str] = []
    if history_path.exists():
        try:
            import json

            with history_path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    decision_id = str(record.get("decision_id", ""))
                    if not decision_id:
                        issues.append(f"decision line {line_number} has no id")
                    decision_ids.append(decision_id)
            if len(decision_ids) != len(set(decision_ids)):
                issues.append("duplicate decision ids")
        except Exception as exc:
            issues.append(f"decision history unreadable: {exc}")
    if state_path.exists():
        try:
            import json

            with state_path.open(encoding="utf-8") as handle:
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
                issues.append(f"paper state missing {sorted(missing)}")
            elif float(state["cash"]) < 0:
                issues.append("paper cash is negative")
        except Exception as exc:
            issues.append(f"paper state unreadable: {exc}")
    checks.append(
        check(
            "paper_ledger_integrity",
            "ERROR" if issues else "HEALTHY",
            "; ".join(issues)
            if issues
            else "Decision history and paper state are consistent or not yet initialized.",
        )
    )

    if state_path.exists():
        with state_path.open(encoding="utf-8") as handle:
            import json

            state = json.load(handle)
        if bool(state.get("overall_loss_stop")):
            risk_status = "ERROR"
            explanation = "Overall paper-trading capital loss limit has been reached."
        elif bool(state.get("breaker_active")):
            risk_status = "WARNING"
            explanation = "Paper-trading drawdown breaker is active."
        else:
            risk_status = "HEALTHY"
            explanation = "Paper-trading risk controls are not currently breached."
        checks.append(check("risk_limits", risk_status, explanation))
    else:
        checks.append(
            check(
                "risk_limits",
                "HEALTHY",
                "Paper ledger is uninitialized; no paper risk limit is active.",
            )
        )

    overall = max(
        (item["status"] for item in checks),
        key=lambda status: LEVEL_RANK[status],
    )
    return {"overall": overall, "as_of": now.isoformat(), "checks": checks}


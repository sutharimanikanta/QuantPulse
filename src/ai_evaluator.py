"""Grounded, read-only AI evaluation with a deterministic fallback."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

import pandas as pd


SYSTEM_PROMPT = """You are a read-only trading research evaluator.
Use only the JSON context supplied by the application. Never invent a metric,
market value, result, warning, or recommendation. Separate measured findings
from hypotheses. Do not claim profitability without evidence. Do not propose
changing parameters directly; recommend controlled experiments for human review.
You cannot modify rules, data, risk controls, or execute orders."""


def _safe_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return default


def build_ai_context(
    snapshot: Any | None,
    health: dict[str, Any],
    paper_summary: dict[str, Any],
    *,
    outputs_dir: Path | str = Path("outputs"),
) -> dict[str, Any]:
    """Build a compact context containing measured application facts only."""
    outputs_dir = Path(outputs_dir)
    scorecard = _safe_json(outputs_dir / "scorecard.json", {})
    ablation = _safe_json(outputs_dir / "ablation.json", [])
    cost_sensitivity = _safe_json(outputs_dir / "cost_sensitivity.json", [])
    latest: dict[str, Any] = {}
    factors: dict[str, float] = {}
    if snapshot is not None:
        date = snapshot.latest_date
        decision = snapshot.decisions.loc[date]
        latest = {
            "session": date.date().isoformat(),
            "source": snapshot.source,
            "stale": bool(snapshot.stale),
            "warnings": list(snapshot.warnings),
            "action": str(decision["action"]),
            "score": (
                float(decision["score"]) if pd.notna(decision["score"]) else None
            ),
            "reason": str(decision["reason"]),
        }
        factors = {
            name: float(snapshot.factors.loc[date, name])
            for name in snapshot.factors.columns
        }
    compact_scorecard = {}
    for key in ("strategy", "niftybees_buy_hold", "nifty50_buy_hold", "cash"):
        metrics = scorecard.get(key)
        if isinstance(metrics, dict):
            compact_scorecard[key] = {
                metric: metrics.get(metric)
                for metric in (
                    "total_return",
                    "cagr",
                    "sharpe_ratio",
                    "sortino_ratio",
                    "max_drawdown",
                    "profit_factor",
                    "win_rate",
                    "trade_count",
                    "time_in_market_pct",
                )
            }
    return {
        "latest_decision": latest,
        "factor_scores": factors,
        "system_health": health,
        "paper_trading": paper_summary,
        "historical_scorecard": compact_scorecard,
        "ablation": [
            {
                "scenario": item.get("scenario"),
                "total_return": item.get("total_return"),
                "sharpe_ratio": item.get("sharpe_ratio"),
                "max_drawdown": item.get("max_drawdown"),
            }
            for item in ablation
            if isinstance(item, dict)
        ],
        "cost_sensitivity": [
            {
                "round_trip_bps": item.get("round_trip_bps"),
                "total_return": item.get("total_return"),
                "sharpe_ratio": item.get("sharpe_ratio"),
            }
            for item in cost_sensitivity
            if isinstance(item, dict)
        ],
        "scope": {
            "historical_backtest_is_separate_from_paper_trading": True,
            "can_modify_rules": False,
            "can_execute_orders": False,
        },
    }


def deterministic_summary(context: dict[str, Any]) -> str:
    health = context.get("system_health", {})
    decision = context.get("latest_decision", {})
    scorecard = context.get("historical_scorecard", {})
    paper = context.get("paper_trading", {})
    checks = {
        item.get("name"): item
        for item in health.get("checks", [])
        if isinstance(item, dict)
    }
    parts = [
        f"System health is {health.get('overall', 'UNKNOWN')}.",
        (
            f"Latest completed decision: {decision.get('action', 'UNKNOWN')} "
            f"on {decision.get('session', 'unknown')}, "
            f"score {decision.get('score', 'unknown')}."
            if decision
            else "No latest decision is available."
        ),
    ]
    freshness = checks.get("data_freshness")
    if freshness:
        parts.append(str(freshness.get("explanation", "")))
    strategy = scorecard.get("strategy", {})
    benchmark = scorecard.get("niftybees_buy_hold", {})
    if strategy and benchmark:
        parts.append(
            f"Historical strategy return is {strategy.get('total_return'):.2%} "
            f"versus NIFTYBEES buy-and-hold {benchmark.get('total_return'):.2%}."
        )
    ablation = context.get("ablation", [])
    if ablation:
        worst = min(
            ablation,
            key=lambda item: float(item.get("total_return") or 0.0),
        )
        parts.append(
            f"The weakest reported ablation scenario is "
            f"{worst.get('scenario')} at {worst.get('total_return'):.2%}."
        )
    if paper:
        parts.append(
            f"Paper equity is {paper.get('equity', 0.0):.2f}; "
            f"realized P&L {paper.get('realized_pnl', 0.0):.2f}, "
            f"unrealized P&L {paper.get('unrealized_pnl', 0.0):.2f}."
        )
    return " ".join(part for part in parts if part)


def deterministic_question_answer(
    question: str,
    context: dict[str, Any],
    summary: str,
) -> str:
    """Answer common evaluator questions without adding unmeasured claims."""
    lowered = question.lower()
    if "buy" in lowered or "before" in lowered:
        decision = context.get("latest_decision", {})
        factors = context.get("factor_scores", {})
        health = context.get("system_health", {})
        scorecard = context.get("historical_scorecard", {})
        ranking = sorted(
            factors.items(),
            key=lambda item: float(item[1]) if item[1] is not None else -1.0,
            reverse=True,
        )
        leading = ", ".join(
            f"{name}={value:.3f}" for name, value in ranking[:2]
        ) if ranking else "not available"
        strategy_return = scorecard.get("strategy", {}).get("total_return")
        benchmark_return = scorecard.get("niftybees_buy_hold", {}).get(
            "total_return"
        )
        checks = [
            item for item in health.get("checks", []) if item.get("status") != "HEALTHY"
        ]
        warnings = "; ".join(
            str(item.get("explanation", item.get("name"))) for item in checks
        ) or "none"
        evidence = "not available"
        if strategy_return is not None and benchmark_return is not None:
            evidence = (
                f"strategy {strategy_return:.2%} versus NIFTYBEES "
                f"{benchmark_return:.2%}"
            )
        return (
            f"Before acting on the latest {decision.get('action', 'UNKNOWN')} signal, "
            f"check: (1) data freshness and OHLC validation; (2) the composite score "
            f"{decision.get('score', 'unknown')}; (3) the strongest current factors, "
            f"{leading}; (4) non-healthy checks: {warnings}; (5) historical evidence: "
            f"{evidence}; and (6) position exposure, stop loss, and transaction costs. "
            "Treat this as paper research, not a purchase recommendation. "
            + summary
        )
    return summary


def evaluate_question(
    question: str,
    context: dict[str, Any],
    *,
    api_key: str | None = None,
    model: str | None = None,
    post: Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]]
    | None = None,
) -> dict[str, Any]:
    """Use Groq when configured; otherwise return measured deterministic context."""
    explicitly_disabled = os.getenv("GROQ_DISABLED", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    key = None if explicitly_disabled else api_key or os.getenv("GROQ_API_KEY")
    context = dict(context)
    context["scope"] = {
        "historical_backtest_is_separate_from_paper_trading": True,
        "can_modify_rules": False,
        "can_execute_orders": False,
    }
    summary = deterministic_summary(context)
    if not key:
        answer = deterministic_question_answer(question, context, summary)
        return {
            "mode": "deterministic_fallback",
            "ai_available": False,
            "answer": (
                (
                    "Groq is explicitly disabled."
                    if explicitly_disabled
                    else "Groq is not configured."
                )
                + " No AI interpretation was generated. "
                "Deterministic measured findings: "
                + answer
            ),
        }

    payload = {
        "model": model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Question: "
                    + question
                    + "\n\nApplication context JSON:\n"
                    + json.dumps(context, sort_keys=True, allow_nan=False)
                ),
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    try:
        if post is None:
            request = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=20) as response:
                result = json.loads(response.read().decode("utf-8"))
        else:
            result = post(
                "https://api.groq.com/openai/v1/chat/completions",
                payload,
                headers,
            )
        text = result["choices"][0]["message"]["content"]
        return {
            "mode": "groq",
            "ai_available": True,
            "answer": text,
            "model": payload["model"],
        }
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            guidance = (
                "Groq rejected API access. Verify or rotate GROQ_API_KEY and "
                "confirm that the Groq account has API access."
            )
        elif exc.code == 429:
            guidance = "Groq rate limit was reached; retry after the account limit resets."
        elif exc.code == 400:
            guidance = (
                "Groq rejected the request. Verify GROQ_MODEL is available to the account."
            )
        else:
            guidance = f"Groq returned HTTP {exc.code}."
        answer = deterministic_question_answer(question, context, summary)
        return {
            "mode": "deterministic_fallback",
            "ai_available": False,
            "http_status": exc.code,
            "answer": (
                f"{guidance} No AI result was used. "
                "Deterministic measured findings: "
                + answer
            ),
        }
    except (urllib.error.URLError, TimeoutError, KeyError, TypeError, json.JSONDecodeError) as exc:
        answer = deterministic_question_answer(question, context, summary)
        return {
            "mode": "deterministic_fallback",
            "ai_available": False,
            "answer": (
                f"Groq evaluation failed ({type(exc).__name__}); no AI result was "
                "used. Deterministic measured findings: "
                + answer
            ),
        }
    except Exception as exc:
        answer = deterministic_question_answer(question, context, summary)
        return {
            "mode": "deterministic_fallback",
            "ai_available": False,
            "answer": (
                f"Groq evaluation failed ({type(exc).__name__}); no AI result was "
                "used. Deterministic measured findings: "
                + answer
            ),
        }


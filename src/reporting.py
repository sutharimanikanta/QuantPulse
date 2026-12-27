"""Performance metrics and persistent backtest reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def calculate_metrics(
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    periods_per_year: int = 252,
) -> dict[str, Any]:
    """Compute portfolio and round-trip performance statistics."""
    if equity_curve.empty:
        raise ValueError("Equity curve cannot be empty.")
    equity = equity_curve["equity"].astype(float)
    daily_returns = equity.pct_change().fillna(0.0)
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    elapsed_days = max(1, (equity.index[-1] - equity.index[0]).days)
    years = elapsed_days / 365.25
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)
    running_peak = equity.cummax()
    max_drawdown = float(((running_peak - equity) / running_peak).max())
    standard_deviation = float(daily_returns.std(ddof=0))
    sharpe = (
        float(daily_returns.mean() / standard_deviation * np.sqrt(periods_per_year))
        if standard_deviation > 0
        else 0.0
    )
    monthly_equity = equity.resample("ME").last()
    periodic_profit = monthly_equity.pct_change().fillna(
        monthly_equity.iloc[0] / equity.iloc[0] - 1.0
    )
    downside = daily_returns[daily_returns < 0]
    downside_deviation = float(downside.std(ddof=0))
    sortino = (
        float(daily_returns.mean() / downside_deviation * np.sqrt(periods_per_year))
        if downside_deviation > 0
        else 0.0
    )
    annualized_volatility = standard_deviation * np.sqrt(periods_per_year)
    calmar = float(cagr / max_drawdown) if max_drawdown > 0 else 0.0
    drawdown = (equity / running_peak - 1.0)
    underwater = drawdown < 0
    recovery_days = int((~underwater).sum() and 0)
    if underwater.any():
        run_lengths = underwater.groupby((~underwater).cumsum()).sum()
        recovery_days = int(run_lengths.max()) if not run_lengths.empty else 0

    pnl = (
        pd.to_numeric(trades.get("net_pnl", pd.Series(dtype=float)), errors="coerce")
        .dropna()
        .astype(float)
    )
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    win_rate = float(len(wins) / len(pnl)) if len(pnl) else 0.0
    if len(losses):
        profit_factor: float | None = float(wins.sum() / abs(losses.sum()))
    else:
        profit_factor = None if len(wins) else 0.0
    return {
        "total_return": total_return,
        "cagr": cagr,
        "periodic_profit": {
            date.strftime("%Y-%m"): float(value)
            for date, value in periodic_profit.items()
        },
        "win_rate": win_rate,
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "annualized_volatility": float(annualized_volatility),
        "calmar_ratio": calmar,
        "max_drawdown_recovery_days": recovery_days,
        "profit_factor": profit_factor,
        "trade_count": int(len(trades)),
        "final_equity": float(equity.iloc[-1]),
        "positive_month_pct": float((periodic_profit > 0).mean()),
        "worst_month": float(periodic_profit.min()),
        "time_in_market_pct": (
            float((equity_curve["position_quantity"] > 0).mean())
            if "position_quantity" in equity_curve
            else 1.0
        ),
    }


def buy_and_hold_curve(
    close: pd.Series,
    initial_capital: float,
    total_cost_bps: float = 0.0,
) -> pd.DataFrame:
    """Build a daily marked-to-market buy-and-hold equity curve."""
    if close.empty or close.iloc[0] <= 0:
        raise ValueError("Buy-and-hold benchmark requires positive close data.")
    entry_cost = total_cost_bps / 10_000.0 / 2.0
    exit_cost = total_cost_bps / 10_000.0 / 2.0
    equity = initial_capital * (close / close.iloc[0]) * (1.0 - entry_cost)
    equity = equity.copy()
    equity.iloc[-1] *= 1.0 - exit_cost
    return pd.DataFrame(
        {
            "equity": equity,
            "cash": 0.0,
            "position_quantity": 1,
            "drawdown": (equity / equity.cummax()) - 1.0,
            "action": "BUY",
            "score": 1.0,
            "reason": "buy-and-hold benchmark",
            "circuit_breaker": False,
        },
        index=close.index,
    )


def create_scorecard(
    strategy_result: dict[str, Any],
    strategy_market: pd.DataFrame,
    benchmark_market: pd.DataFrame,
    *,
    periods_per_year: int,
    initial_capital: float,
    total_cost_bps: float,
) -> dict[str, Any]:
    """Create same-window strategy, asset, benchmark, and cash comparisons."""
    strategy_equity = strategy_result["equity_curve"]
    strategy_trades = strategy_result["trades"]
    strategy_metrics = calculate_metrics(
        strategy_equity, strategy_trades, periods_per_year=periods_per_year
    )
    comparisons: dict[str, Any] = {"strategy": strategy_metrics}
    for label, close in {
        "niftybees_buy_hold": strategy_market["Close"],
        "nifty50_buy_hold": benchmark_market["Close"],
    }.items():
        curve = buy_and_hold_curve(close, initial_capital, total_cost_bps)
        comparisons[label] = calculate_metrics(
            curve, pd.DataFrame(), periods_per_year=periods_per_year
        )
    cash_index = strategy_equity.index
    cash_curve = pd.DataFrame(
        {
            "equity": initial_capital,
            "cash": initial_capital,
            "position_quantity": 0,
            "drawdown": 0.0,
            "action": "STAY OUT",
            "score": 0.5,
            "reason": "cash baseline",
            "circuit_breaker": False,
        },
        index=cash_index,
    )
    comparisons["cash"] = calculate_metrics(
        cash_curve, pd.DataFrame(), periods_per_year=periods_per_year
    )
    comparisons["relative"] = {
        "alpha_vs_niftybees": strategy_metrics["total_return"]
        - comparisons["niftybees_buy_hold"]["total_return"],
        "alpha_vs_nifty50": strategy_metrics["total_return"]
        - comparisons["nifty50_buy_hold"]["total_return"],
    }
    return comparisons


def save_reports(
    result: dict[str, pd.DataFrame | dict[str, float | str | bool]],
    metrics: dict[str, Any],
    output_dir: Path | str = Path("outputs"),
) -> None:
    """Persist standard CSV/JSON files and required Matplotlib charts."""
    output_dir = Path(output_dir)
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    trades = result["trades"]
    equity = result["equity_curve"]
    assert isinstance(trades, pd.DataFrame) and isinstance(equity, pd.DataFrame)

    trades.to_csv(output_dir / "trades.csv", index=False)
    equity.to_csv(output_dir / "equity_curve.csv", index=True, index_label="date")
    serializable_metrics = dict(metrics)
    metadata = result["metadata"]
    if isinstance(metadata, dict):
        serializable_metrics.update(metadata)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(serializable_metrics, handle, indent=2, allow_nan=False)

    equity_series = equity["equity"].astype(float)
    running_peak = equity_series.cummax()
    drawdown = (running_peak - equity_series) / running_peak
    monthly = equity_series.resample("ME").last().pct_change().fillna(0.0)

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(equity.index, equity_series, linewidth=1.5)
    axis.set_title("Equity Curve")
    axis.set_ylabel("Portfolio value")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(charts_dir / "equity_curve.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 4))
    axis.fill_between(drawdown.index, drawdown * 100.0, 0, color="firebrick", alpha=0.6)
    axis.set_title("Drawdown")
    axis.set_ylabel("Drawdown (%)")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(charts_dir / "drawdown.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 4))
    colors = ["seagreen" if value >= 0 else "firebrick" for value in monthly]
    axis.bar(monthly.index, monthly * 100.0, color=colors, width=20)
    axis.set_title("Monthly Returns")
    axis.set_ylabel("Return (%)")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(charts_dir / "monthly_returns.png", dpi=150)
    plt.close(figure)

    assert (output_dir / "trades.csv").stat().st_size > 0
    assert (output_dir / "equity_curve.csv").stat().st_size > 0
    assert (output_dir / "metrics.json").stat().st_size > 0


def target_attainment(
    metrics: dict[str, Any],
    periodic_target: float,
) -> dict[str, Any]:
    monthly = pd.Series(metrics.get("periodic_profit", {}), dtype=float)
    return {
        "periodic_target": periodic_target,
        "months_evaluated": int(len(monthly)),
        "months_meeting_target": int((monthly >= periodic_target).sum()),
        "target_hit_rate": float((monthly >= periodic_target).mean())
        if len(monthly)
        else 0.0,
        "average_periodic_return": float(monthly.mean()) if len(monthly) else 0.0,
    }


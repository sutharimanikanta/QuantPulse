#!/usr/bin/env python
"""Generate a one-page PDF design, limits, and AI-log submission artifact."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[1]


def wrapped(text: str, width: int = 100) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def main() -> None:
    with (ROOT / "outputs" / "scorecard.json").open(encoding="utf-8") as handle:
        scorecard = json.load(handle)
    baseline_path = ROOT / "outputs" / "baseline_raw" / "metrics.json"
    with baseline_path.open(encoding="utf-8") as handle:
        baseline = json.load(handle)
    output = ROOT / "Dumroo_One_Page_Design.pdf"
    strategy = scorecard["strategy"]
    asset = scorecard["niftybees_buy_hold"]
    index = scorecard["nifty50_buy_hold"]
    target = scorecard["target_attainment"]

    figure = plt.figure(figsize=(8.27, 11.69))
    figure.patch.set_facecolor("white")
    ax = figure.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.06, 0.95, "Dumroo 5-Factor Trading Decision System", size=18, weight="bold", color="#173a70")
    ax.text(0.06, 0.925, "One-page design, limits, evidence and AI log", size=10, color="#555555")
    y = 0.89

    sections = [
        (
            "DESIGN",
            "NIFTYBEES.NS daily, long-only. Close-t signal and next-open fill. Five factors: "
            "63/126-day trend, NIFTY regime, inverse volatility, volume accumulation, and "
            "overnight-to-intraday drift. Fixed weights 30/25/15/15/15 with contribution reasons.",
        ),
        (
            "RISK & TARGETS",
            "1% nominal risk/trade, 4% stop, 8% trade target, 15% circuit-breaker drawdown, "
            "15% overall capital loss stop, whole-share sizing, and commission/STT/slippage on every fill. "
            "Monthly profit target is 1%; misses are reported.",
        ),
        (
            "EVIDENCE",
            f"Raw baseline: {baseline['total_return']:.2%} return, {baseline['sharpe_ratio']:.2f} Sharpe, "
            f"{baseline['trade_count']} trades. It is preserved because a temporary 10x Yahoo quote anomaly "
            f"triggered the permanent breaker. Corrected strategy: {strategy['total_return']:.2%}, "
            f"Sharpe {strategy['sharpe_ratio']:.2f}, max drawdown {strategy['max_drawdown']:.2%}, "
            f"{strategy['trade_count']} trades. Same-window NIFTYBEES: {asset['total_return']:.2%}; "
            f"NIFTY 50: {index['total_return']:.2%}. Monthly target hit rate: {target['target_hit_rate']:.1%}.",
        ),
        (
            "LIMITS & NON-IMPROVEMENTS",
            "The corrected composite still underperforms buy-and-hold and validation ablations remain negative. "
            "Daily OHLC cannot resolve intrabar stop/target order. No ML, LLM inference, candles pattern model, "
            "RSI/MACD, options, multi-stock basket, or real money was added because they would obscure the "
            "weak core thesis rather than validate it.",
        ),
        (
            "AI LOG",
            "AI scaffolded code, diagnostics, tests, demo and writing. It initially misread the 10x quote event "
            "as a market gap and overvalued the five-trade result. Human review added immutable raw evidence, "
            "continuity checks, controlled ablation, benchmarks, cost sensitivity and explicit negative findings.",
        ),
        (
            "REPRODUCE",
            "python -m unittest discover -s tests -v | python scripts/run_backtest.py --split full --offline | "
            "python scripts/run_ablation.py --offline | python scripts/run_cost_sensitivity.py | "
            "streamlit run scripts/streamlit_app.py",
        ),
    ]
    for heading, text in sections:
        y -= 0.035
        ax.text(0.06, y, heading, size=10, weight="bold", color="#1f5aa6")
        y -= 0.022
        body = wrapped(text, 105)
        lines = body.count("\n") + 1
        ax.text(0.06, y, body, size=8.5, va="top", linespacing=1.35, color="#222222")
        y -= 0.014 * lines + 0.025

    ax.text(
        0.06,
        0.035,
        "Historical/simulated research only. Complete code, baseline, scorecard, trades, charts and demo are included.",
        size=8,
        color="#555555",
    )
    with PdfPages(output) as pdf:
        pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()


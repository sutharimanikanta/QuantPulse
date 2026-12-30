"""Evidence-based explanations and diagnostics for the research UI."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .factors import FACTOR_COLUMNS


FACTOR_DEFINITIONS = {
    "trend_persistence": {
        "calculation": (
            "A blend of 63-day and 126-day returns, excluding the latest five "
            "sessions, ranked inside the latest 252-day history."
        ),
        "low": "Momentum is in the lower part of its recent historical range.",
        "middle": "Momentum is near the middle of its recent historical range.",
        "high": "Momentum is in the upper part of its recent historical range.",
        "limitation": (
            "A high percentile is relative to recent history; it is not a probability "
            "of profit and may occur before a reversal."
        ),
    },
    "market_regime": {
        "calculation": (
            "Adds two yes/no checks: NIFTY is above SMA 100 and its 20-day volatility "
            "is at or below the rolling 75th percentile."
        ),
        "low": "Neither the benchmark trend nor the volatility condition is favorable.",
        "middle": "Exactly one of the two regime conditions is favorable.",
        "high": "Both the benchmark trend and volatility conditions are favorable.",
        "limitation": (
            "This factor is discrete (0, 0.5, 1), not a probability. It also acts as "
            "a hard zero-regime gate in the decision engine."
        ),
    },
    "inverse_volatility": {
        "calculation": (
            "One minus the rolling percentile rank of annualized 20-day NIFTYBEES "
            "return volatility."
        ),
        "low": "Recent volatility is high relative to its rolling history.",
        "middle": "Recent volatility is near its rolling midpoint.",
        "high": "Recent volatility is low relative to its rolling history.",
        "limitation": (
            "Low volatility can precede either calm trends or a sharp regime change; "
            "the score does not predict direction."
        ),
    },
    "volume_accumulation": {
        "calculation": (
            "The log of 20-day up-day volume divided by down-day volume, mapped "
            "between rolling 5th and 95th percentile bounds."
        ),
        "low": "Up-day volume is weak relative to down-day volume in recent history.",
        "middle": "The up/down volume balance is near the middle of recent history.",
        "high": "Up-day volume is strong relative to down-day volume in recent history.",
        "limitation": (
            "ETF volume can reflect market making and flows. High volume does not "
            "guarantee a positive future return."
        ),
    },
    "overnight_drift": {
        "calculation": (
            "Twenty-day cumulative overnight minus intraday log return, mapped "
            "between rolling 5th and 95th percentile bounds."
        ),
        "low": "Overnight return has been weak relative to intraday return.",
        "middle": "The overnight/intraday difference is near the recent midpoint.",
        "high": "Overnight return has been strong relative to intraday return.",
        "limitation": (
            "Daily OHLC data cannot identify the intraday timing or liquidity cause; "
            "the signal may behave differently across market regimes."
        ),
    },
}

PAGE_GUIDES = {
    "Overview": {
        "what": "A current operational summary of the latest completed daily data, decision, paper account, and system health.",
        "why": "It answers what happened latest without requiring the user to inspect every module.",
        "how": "The app recalculates causal factors, applies the fixed weighted score and regime gate, then marks the paper account separately.",
        "interpret": "A BUY is only a rule output. Check data freshness, health, benchmark evidence, and the factor explanation before treating it as useful.",
        "look": "Good: recent valid data, HEALTHY/WARNING understood, clear factor reasons. Concerning: stale data, unexplained ERROR, or a BUY despite strongly negative benchmark evidence.",
        "conclusion": "Use this page for status, not performance proof. Historical and paper results are deliberately separate.",
        "limitations": "The displayed candle is daily and completed, not a live quote. No chart or signal guarantees a future return.",
    },
    "Factor Intelligence": {
        "what": "A breakdown of the five normalized inputs, their weights, and observed historical association.",
        "why": "It separates a high factor score from predictive usefulness and exposes duplicated or weak factors.",
        "how": "Scores are calculated by the existing factor engine; forward-return diagnostics are descriptive research only.",
        "interpret": "Score means relative position in the factor's own history or a discrete regime state. Weighted contribution means score multiplied by its fixed weight.",
        "look": "Useful evidence is stable factor behavior across folds, consistent sign, and no excessive correlation. A score near 1 alone is not good evidence.",
        "conclusion": "A factor can support today's composite while still having weak or negative historical usefulness.",
        "limitations": "Historical association is not causation, and full-sample diagnostics are not an out-of-sample validation result.",
    },
    "Backtest Lab": {
        "what": "A diagnostic replay of the fixed strategy on historical completed daily data.",
        "why": "It tests whether entries, exits, costs, and risk rules would have produced a defensible outcome.",
        "how": "Signals are generated at close t, executed at open t+1, then evaluated with configured costs, stops, targets, and risk limits.",
        "interpret": "Compare return, drawdown, exposure, costs, and loss attribution with the same-date NIFTYBEES and NIFTY 50 benchmarks.",
        "look": "Concerning: negative benchmark gap, concentrated losses by one exit type, high cost drag, long periods missing market gains, or high turnover.",
        "conclusion": "The current corrected strategy underperforms buy-and-hold; the page is intended to explain why, not hide it.",
        "limitations": "Daily OHLC cannot resolve every intrabar stop/target sequence. Historical results do not guarantee forward performance.",
    },
    "Paper Trading": {
        "what": "A separate forward simulation account that records new decisions without touching historical reports.",
        "why": "It allows observation of future completed sessions without claiming those observations are a historical backtest.",
        "how": "A close-time decision is queued and can fill only at the next session's open; duplicate sessions are ignored.",
        "interpret": "Realised P&L is from closed trades. Unrealised P&L is the open position marked at the latest completed close.",
        "look": "Good: new sessions processed once, fills follow next-open rules, and outcomes match the ledger. Concerning: duplicate sessions, corrupted state, stale inputs, or unexplained P&L.",
        "conclusion": "A growing paper sample can test whether decisions behave consistently outside the historical reports.",
        "limitations": "Paper fills cannot model real intraday liquidity, spreads, broker rejection, or order execution latency.",
    },
    "Risk Monitor": {
        "what": "Deterministic checks on data, calculations, paper state, and configured loss controls.",
        "why": "It prevents a mathematically valid signal from being mistaken for a trustworthy operational result.",
        "how": "Each check independently returns HEALTHY, WARNING, or ERROR; Groq is not required.",
        "interpret": "WARNING means inspect or proceed cautiously. ERROR means the affected result should not be trusted.",
        "look": "Good: OHLC/factors/decisions/ledger are HEALTHY. Concerning: stale provider data, missing rows, invalid actions, duplicate decisions, or breached limits.",
        "conclusion": "A risk-control status describes system reliability, not expected market profit.",
        "limitations": "Checks cover known failure modes only. They cannot detect every provider or corporate-action error.",
    },
    "AI Evaluator": {
        "what": "An optional contextual research assistant over measured application facts.",
        "why": "It summarizes the same evidence conversationally and suggests controlled investigations after the deterministic summary.",
        "how": "The app first computes research findings locally, then optionally asks Groq to explain that structured context.",
        "interpret": "Measured findings are factual outputs. Suggested investigations are hypotheses and require human validation.",
        "look": "Useful: the answer cites actual metrics and distinguishes observation from hypothesis. Concerning: invented facts, profitability claims, or recommendations to change rules automatically.",
        "conclusion": "Use the assistant after reading the page evidence; it is not needed for core understanding and does not make decisions.",
        "limitations": "An LLM can misinterpret context and cannot prove a strategy change. It cannot alter rules, data, or execution state.",
    },
}


def factor_interpretation(name: str, score: float) -> str:
    definition = FACTOR_DEFINITIONS[name]
    if name == "market_regime":
        if score <= 0.0:
            band = "low"
        elif score >= 1.0:
            band = "high"
        else:
            band = "middle"
        return str(definition[band])
    if name in {"trend_persistence", "inverse_volatility"}:
        prefix = (
            "Momentum ranks above"
            if name == "trend_persistence"
            else "The inverse-volatility rank is above"
        )
        return (
            f"{prefix} approximately {score:.1%} of comparable values in the "
            "rolling window."
        )
    return (
        f"The current raw feature lies at approximately {score:.1%} of the "
        "distance between its rolling 5th and 95th percentile bounds "
        "(values outside the bounds are clipped)."
    )


def calculate_factor_diagnostics(
    market: pd.DataFrame,
    factors: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5, 20),
) -> pd.DataFrame:
    """Compute descriptive forward-return association without altering signals."""
    rows: list[dict[str, Any]] = []
    close = market["Close"].reindex(factors.index)
    for name in FACTOR_COLUMNS:
        values = pd.to_numeric(factors[name], errors="coerce")
        row: dict[str, Any] = {
            "factor": name,
            "coverage": float(values.notna().mean()),
            "latest_score": float(values.dropna().iloc[-1])
            if values.notna().any()
            else np.nan,
        }
        for horizon in horizons:
            forward = close.shift(-horizon) / close - 1.0
            paired = pd.concat(
                {"factor": values, "forward": forward}, axis=1
            ).dropna()
            row[f"ic_{horizon}d"] = (
                float(paired.corr(method="spearman").iloc[0, 1])
                if len(paired) > 2
                else np.nan
            )
            row[f"mean_return_{horizon}d"] = (
                float(forward.reindex(paired.index).mean())
                if len(paired)
                else np.nan
            )
        row["observed_direction"] = (
            "positive association"
            if row["ic_20d"] > 0
            else "negative association"
            if row["ic_20d"] < 0
            else "no measured association"
        )
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_backtest(
    market: pd.DataFrame,
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
    scorecard: dict[str, Any],
    factors: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Calculate loss, exit, cost, and benchmark opportunity diagnostics."""
    if trades.empty:
        return {
            "trade_count": 0,
            "total_costs": 0.0,
            "exit_attribution": pd.DataFrame(),
            "missed_market_return": 0.0,
            "exposure_pct": 0.0,
            "winning_trades": 0,
            "losing_trades": 0,
            "negative_20d_entry_pct": np.nan,
            "positive_market_negative_trade": 0,
            "regime_attribution": pd.DataFrame(),
        }
    net = pd.to_numeric(trades["net_pnl"], errors="coerce").fillna(0.0)
    costs = pd.to_numeric(trades["costs"], errors="coerce").fillna(0.0)
    exit_attribution = (
        pd.DataFrame({"exit_reason": trades["exit_reason"], "net_pnl": net})
        .groupby("exit_reason")
        .agg(trades=("net_pnl", "size"), net_pnl=("net_pnl", "sum"))
        .reset_index()
    )
    asset_returns = market["Close"].pct_change().fillna(0.0)
    aligned = equity_curve.reindex(market.index).dropna(subset=["position_quantity"])
    out_of_market = aligned["position_quantity"] <= 0
    missed = float(
        np.prod(
            1.0
            + pd.Series(asset_returns).reindex(aligned.index).where(out_of_market, 0.0)
        )
        - 1.0
    )
    strategy = scorecard.get("strategy", {})
    benchmark = scorecard.get("niftybees_buy_hold", {})
    work = trades.copy()
    work["entry_market_close"] = work["entry_date"].map(market["Close"])
    work["exit_market_close"] = work["exit_date"].map(market["Close"])
    work["market_holding_return"] = (
        work["exit_market_close"] / work["entry_market_close"] - 1.0
    )
    positive_market_negative_trade = int(
        ((work["market_holding_return"] > 0) & (net.reindex(work.index) < 0)).sum()
    )
    entry_20d_returns = []
    market_positions = pd.Series(
        range(len(market)), index=pd.DatetimeIndex(market.index)
    )
    for entry_date in pd.to_datetime(work["entry_date"]):
        if entry_date not in market_positions.index:
            entry_20d_returns.append(np.nan)
            continue
        start_position = int(market_positions.loc[entry_date])
        end_position = start_position + 20
        if end_position >= len(market):
            entry_20d_returns.append(np.nan)
        else:
            entry_20d_returns.append(
                float(market["Close"].iloc[end_position] / market["Close"].iloc[start_position] - 1.0)
            )
    entry_20d = pd.Series(entry_20d_returns, index=work.index, dtype=float)
    entry_observations = entry_20d.dropna()
    years = pd.to_datetime(work["entry_date"]).dt.year
    year_attribution = (
        pd.DataFrame({"year": years, "net_pnl": net.reindex(work.index)})
        .groupby("year")
        .agg(trades=("net_pnl", "size"), net_pnl=("net_pnl", "sum"))
        .reset_index()
    )
    regime_attribution = pd.DataFrame()
    if factors is not None and "market_regime" in factors:
        regime_values = pd.to_numeric(
            factors["market_regime"], errors="coerce"
        )
        work["entry_regime"] = pd.to_datetime(work["entry_date"]).map(regime_values)
        regime_attribution = (
            work.assign(net_pnl=net.reindex(work.index))
            .dropna(subset=["entry_regime"])
            .groupby("entry_regime")
            .agg(
                trades=("net_pnl", "size"),
                net_pnl=("net_pnl", "sum"),
                win_rate=("net_pnl", lambda values: float((values > 0).mean())),
            )
            .reset_index()
        )
    return {
        "trade_count": int(len(trades)),
        "total_costs": float(costs.sum()),
        "cost_drag_pct_initial": float(
            costs.sum() / float(strategy.get("final_equity", 1.0) + costs.sum())
        ),
        "exit_attribution": exit_attribution,
        "missed_market_return": missed,
        "exposure_pct": float(
            (aligned["position_quantity"] > 0).mean()
        ),
        "winning_trades": int((net > 0).sum()),
        "losing_trades": int((net < 0).sum()),
        "negative_20d_entry_pct": (
            float((entry_observations < 0).mean())
            if len(entry_observations)
            else np.nan
        ),
        "positive_market_negative_trade": positive_market_negative_trade,
        "year_attribution": year_attribution,
        "regime_attribution": regime_attribution,
        "strategy_return": float(strategy.get("total_return", np.nan)),
        "benchmark_return": float(benchmark.get("total_return", np.nan)),
        "return_gap": float(
            strategy.get("total_return", np.nan)
            - benchmark.get("total_return", np.nan)
        ),
    }


def learning_insights(
    factor_diagnostics: pd.DataFrame,
    backtest_diagnostics: dict[str, Any],
    ablation: list[dict[str, Any]],
    cost_sensitivity: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build measured findings and explicitly labelled investigation hypotheses."""
    insights: list[dict[str, str]] = []
    strategy_return = backtest_diagnostics.get("strategy_return", np.nan)
    benchmark_return = backtest_diagnostics.get("benchmark_return", np.nan)
    if np.isfinite(strategy_return) and np.isfinite(benchmark_return):
        insights.append(
            {
                "type": "Measured observation",
                "observation": "The strategy underperforms same-window NIFTYBEES buy-and-hold.",
                "evidence": (
                    f"Strategy {strategy_return:.2%} versus NIFTYBEES "
                    f"{benchmark_return:.2%}; gap "
                    f"{backtest_diagnostics.get('return_gap', np.nan):.2%}."
                ),
                "explanation": (
                    "Hypothesis: the strategy's cash exposure and loss exits capture "
                    "only part of prolonged market gains."
                ),
                "investigation": (
                    "Compare time-in-market, missed-return periods, and no-exit "
                    "baselines by market regime."
                ),
                "validation": (
                    "Require a train/validation candidate to outperform the relevant "
                    "benchmark or lower drawdown, then test once on locked unseen data."
                ),
            }
        )

    exposure = backtest_diagnostics.get("exposure_pct")
    missed = backtest_diagnostics.get("missed_market_return")
    if exposure is not None and missed is not None:
        insights.append(
            {
                "type": "Measured observation",
                "observation": "The strategy is out of the market for a material share of sessions.",
                "evidence": (
                    f"Exposure is {exposure:.1%}; compounding NIFTYBEES return while "
                    f"the strategy had no position is {missed:.2%}."
                ),
                "explanation": (
                    "Hypothesis: strict entry gating or stop/cooldown periods exclude "
                    "long positive market sequences."
                ),
                "investigation": (
                    "Attribute missed return by regime, year, and consecutive-days "
                    "out rather than relaxing thresholds globally."
                ),
                "validation": (
                    "Use controlled regime and threshold experiments on validation "
                    "folds with unchanged locked test data."
                ),
            }
        )

    exits = backtest_diagnostics.get("exit_attribution")
    if isinstance(exits, pd.DataFrame) and not exits.empty:
        worst = exits.sort_values("net_pnl").iloc[0]
        insights.append(
            {
                "type": "Measured observation",
                "observation": f"The largest aggregate exit loss comes from {worst['exit_reason']}.",
                "evidence": (
                    f"{int(worst['trades'])} trades attributed "
                    f"₹{float(worst['net_pnl']):,.0f} net P&L."
                ),
                "explanation": (
                    "Hypothesis: the fixed stop/target horizon is poorly aligned with "
                    "the medium-term factors."
                ),
                "investigation": (
                    "Compare existing exits with one time-based, one volatility-based, "
                    "and one trailing condition on the same entries."
                ),
                "validation": (
                    "Check costs, trade count, drawdown, MAE/MFE, and walk-forward "
                    "stability; select on validation only."
                ),
            }
        )

    negative_entry = backtest_diagnostics.get("negative_20d_entry_pct")
    positive_market_loss = backtest_diagnostics.get(
        "positive_market_negative_trade", 0
    )
    if negative_entry is not None and np.isfinite(negative_entry):
        insights.append(
            {
                "type": "Measured diagnostic",
                "observation": "Some BUY entries are followed by negative 20-session market returns.",
                "evidence": (
                    f"{negative_entry:.1%} of completed historical entries with "
                    f"enough forward data had negative 20-session NIFTYBEES return."
                ),
                "explanation": (
                    "Hypothesis: entry timing or the regime gate is too permissive, "
                    "or the 20-session horizon is not aligned with the signal."
                ),
                "investigation": (
                    "Compare 1, 5, 20, and 63-session outcomes by factor score, "
                    "regime state, and entry reason."
                ),
                "validation": (
                    "Require stable improvements across multiple walk-forward "
                    "folds, not a single full-sample cutoff."
                ),
            }
        )
    if positive_market_loss:
        insights.append(
            {
                "type": "Measured diagnostic",
                "observation": (
                    "Some trades lose money even while NIFTYBEES rises over the "
                    "trade's entry-to-exit window."
                ),
                "evidence": (
                    f"{positive_market_loss} completed trades had positive "
                    "product return during the holding window but negative net P&L."
                ),
                "explanation": (
                    "Hypothesis: slippage, exits, or adverse path movement causes "
                    "the strategy to realize losses before later price recovery."
                ),
                "investigation": (
                    "Compare existing stop/target timing with path-based MAE/MFE and "
                    "alternative exit policies on unchanged entries."
                ),
                "validation": (
                    "Validate any exit change on out-of-sample folds with costs and "
                    "unchanged entry rules."
                ),
            }
        )

    regime_attribution = backtest_diagnostics.get("regime_attribution")
    if isinstance(regime_attribution, pd.DataFrame) and not regime_attribution.empty:
        worst_regime = regime_attribution.sort_values("net_pnl").iloc[0]
        regime_value = float(worst_regime["entry_regime"])
        state = (
            "both favorable"
            if regime_value == 1.0
            else "neither favorable"
            if regime_value == 0.0
            else "one of two favorable"
        )
        insights.append(
            {
                "type": "Measured diagnostic",
                "observation": (
                    f"Entries during the {state} regime state have the weakest "
                    "aggregate trade P&L."
                ),
                "evidence": (
                    f"Regime score {regime_value:.1f}: "
                    f"{int(worst_regime['trades'])} trades, "
                    f"₹{float(worst_regime['net_pnl']):,.0f} net P&L, "
                    f"{float(worst_regime['win_rate']):.1%} win rate."
                ),
                "explanation": (
                    "Hypothesis: the two component regime checks interact with the "
                    "entry/exit horizon differently than the additive score assumes."
                ),
                "investigation": (
                    "Measure entries and exits separately by each regime component, "
                    "not just the combined 0/0.5/1 value."
                ),
                "validation": (
                    "Require regime results to be stable across chronological folds "
                    "before changing the gate or factor weight."
                ),
            }
        )

    if not factor_diagnostics.empty:
        weakest = factor_diagnostics.dropna(subset=["ic_20d"]).sort_values(
            "ic_20d"
        ).iloc[0]
        insights.append(
            {
                "type": "Measured diagnostic",
                "observation": (
                    f"{weakest['factor']} has the weakest observed 20-day "
                    "rank association."
                ),
                "evidence": (
                    f"Full-sample Spearman association {float(weakest['ic_20d']):+.3f}; "
                    "this is descriptive, not out-of-sample proof."
                ),
                "explanation": (
                    "Hypothesis: the factor's normalization or horizon does not match "
                    "the execution horizon."
                ),
                "investigation": (
                    "Run leave-one-out ablation, standalone factor return groups, and "
                    "split stability before changing its weight."
                ),
                "validation": (
                    "Require consistent direction across folds and a cost-adjusted "
                    "improvement, not a single favorable full-sample result."
                ),
            }
        )

    if ablation:
        baseline = next(
            (item for item in ablation if item.get("scenario") == "baseline"), None
        )
        helpful = sorted(
            (
                item
                for item in ablation
                if item.get("scenario") != "baseline"
                and item.get("total_return") is not None
            ),
            key=lambda item: float(item["total_return"]),
            reverse=True,
        )
        if baseline and helpful:
            best = helpful[0]
            insights.append(
                {
                    "type": "Measured diagnostic",
                    "observation": "Removing or disabling one component changes validation performance.",
                    "evidence": (
                        f"Baseline {float(baseline['total_return']):.2%}; "
                        f"{best['scenario']} {float(best['total_return']):.2%}."
                    ),
                    "explanation": (
                        "Hypothesis: the selected component may duplicate another "
                        "factor or conflict with the regime/exit rules."
                    ),
                    "investigation": (
                        "Repeat factor-removal, factor-only, and gate-only variants "
                        "with weights and splits held constant."
                    ),
                    "validation": (
                        "Choose any simplification using validation evidence only, "
                        "then freeze before final test."
                    ),
                }
            )

    if cost_sensitivity:
        returns = [float(item["total_return"]) for item in cost_sensitivity]
        if returns:
            spread = max(returns) - min(returns)
            insights.append(
                {
                    "type": "Measured diagnostic",
                    "observation": "The result is sensitive to assumed transaction cost.",
                    "evidence": (
                        f"Reported returns span {min(returns):.2%} to "
                        f"{max(returns):.2%} across tested cost levels "
                        f"(spread {spread:.2%})."
                    ),
                    "explanation": (
                        "Hypothesis: frequent small trades consume part of the signal "
                        "edge, especially for ETF-level expected moves."
                    ),
                    "investigation": (
                        "Segment costs by entry, exit reason, turnover, and holding period."
                    ),
                    "validation": (
                        "Confirm improvement at realistic 5–50 bps scenarios without "
                        "changing cost inputs after test observation."
                    ),
                }
            )
    return insights

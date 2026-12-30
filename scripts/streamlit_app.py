#!/usr/bin/env python
"""Professional, offline-first trading research dashboard."""

from __future__ import annotations

import hashlib
import html
import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai_evaluator import build_ai_context, evaluate_question
from src.factors import FACTOR_COLUMNS
from src.monitoring import decision_record, refresh_snapshot
from src.paper_trading import PaperLedger
from src.runtime_config import load_local_env, resolve_runtime_secret
from src.reporting import buy_and_hold_curve
from src.research_insights import (
    FACTOR_DEFINITIONS,
    PAGE_GUIDES,
    analyze_backtest,
    calculate_factor_diagnostics,
    factor_interpretation,
    learning_insights,
)
from src.system_health import evaluate_health


FACTOR_HELP = {
    "trend_persistence": "63/126-day momentum with the latest five days excluded.",
    "market_regime": "Benchmark SMA trend combined with the rolling volatility regime.",
    "inverse_volatility": "Higher scores indicate lower rolling annualized volatility.",
    "volume_accumulation": "Up-day volume relative to down-day volume over 20 sessions.",
    "overnight_drift": "Twenty-day overnight return less intraday return.",
}


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return default


def metric_row(metrics: dict, keys: tuple[str, ...]) -> dict:
    return {key: metrics.get(key) for key in keys}


def page_guide(name: str) -> None:
    guide = PAGE_GUIDES[name]
    with st.expander(f"How to use {name}", expanded=False):
        guide_cols = st.columns(2)
        guide_cols[0].markdown(
            f"**What is this page?**  \n{guide['what']}\n\n"
            f"**Why does it exist?**  \n{guide['why']}\n\n"
            f"**How does it work?**  \n{guide['how']}"
        )
        guide_cols[1].markdown(
            f"**How do I interpret it?**  \n{guide['interpret']}\n\n"
            f"**What should I look for?**  \n{guide['look']}\n\n"
            f"**What can I conclude?**  \n{guide['conclusion']}\n\n"
            f"**Limitations**  \n{guide['limitations']}"
        )


def percent(value: Any) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):.2%}"


def number(value: Any, digits: int = 2) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):.{digits}f}"


st.set_page_config(
    page_title="Dumroo Trading Research Terminal",
    page_icon="◆",
    layout="wide",
)
st.markdown(
    """
<style>
  .stApp {background:#07111f;color:#e2e8f0;}
  [data-testid="stSidebar"] {background:#0b1728;border-right:1px solid #20324d;}
  [data-testid="stMetric"] {background:#0d1b2e;border:1px solid #20324d;
    border-radius:10px;padding:12px;}
  [data-testid="stMetricLabel"] {color:#94a3b8;}
  [data-testid="stMetricValue"] {color:#f8fafc;}
  .terminal-card {background:#0d1b2e;border:1px solid #20324d;border-radius:10px;
    padding:16px;margin-bottom:12px;}
  .eyebrow {color:#38bdf8;font-size:.75rem;letter-spacing:.12em;font-weight:700;}
  .signal-buy {color:#22c55e;font-size:1.7rem;font-weight:800;}
  .signal-sell {color:#ef4444;font-size:1.7rem;font-weight:800;}
  .signal-neutral {color:#f59e0b;font-size:1.7rem;font-weight:800;}
</style>
""",
    unsafe_allow_html=True,
)

with (ROOT / "config" / "strategy.yaml").open(encoding="utf-8") as handle:
    config = yaml.safe_load(handle)
load_local_env(ROOT / ".env")
try:
    streamlit_secrets = st.secrets
except Exception:
    streamlit_secrets = {}
groq_api_key = resolve_runtime_secret("GROQ_API_KEY", streamlit_secrets)
groq_model = resolve_runtime_secret(
    "GROQ_MODEL", streamlit_secrets, "llama-3.3-70b-versatile"
)
config_hash = hashlib.sha256(
    yaml.safe_dump(config, sort_keys=True).encode("utf-8")
).hexdigest()[:12]


@st.cache_data(show_spinner=False)
def cached_snapshot():
    return refresh_snapshot(config, root=ROOT, offline=True)


if "snapshot" not in st.session_state:
    try:
        st.session_state.snapshot = cached_snapshot()
        st.session_state.snapshot_error = None
    except Exception as exc:
        st.session_state.snapshot = None
        st.session_state.snapshot_error = (
            f"{type(exc).__name__}: {exc}"
        )
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.sidebar.markdown("## DUMROO RESEARCH")
st.sidebar.caption(f"Locked config {config_hash}")
st.sidebar.markdown("---")
if st.sidebar.button("Refresh completed daily data", use_container_width=True):
    with st.spinner("Refreshing Yahoo Finance daily candles..."):
        try:
            st.session_state.snapshot = refresh_snapshot(
                config, root=ROOT, offline=False
            )
            st.session_state.snapshot_error = None
            st.cache_data.clear()
            st.sidebar.success(
                "Refresh attempted; freshness status is shown in Overview."
            )
        except Exception as exc:
            st.session_state.snapshot_error = f"{type(exc).__name__}: {exc}"
            st.sidebar.error(
                "Refresh failed. The previous valid snapshot remains displayed."
                if st.session_state.snapshot is not None
                else "Refresh failed and no cached snapshot is available."
            )
st.sidebar.caption(
    "Paper trading only. No broker connection, intraday price, or order placement."
)
st.sidebar.markdown("---")
st.sidebar.markdown("### Environment")
st.sidebar.write(
    {
        "data_provider": "Yahoo Finance via yfinance",
        "cache_mode": st.session_state.snapshot.source,
        "groq_configured": bool(groq_api_key),
        "groq_disabled": bool(
            os.getenv("GROQ_DISABLED", "").strip().lower()
            in {"1", "true", "yes"}
        ),
        "paper_storage": "ephemeral on Streamlit Cloud; persistent locally",
    }
)

snapshot = st.session_state.snapshot
if snapshot is None:
    missing_health = evaluate_health(
        None, config, paper_output_dir=ROOT / "outputs" / "paper"
    )
    st.error(
        "No market data is available. The application will not fabricate a "
        f"snapshot. {st.session_state.snapshot_error}"
    )
    st.json(missing_health)
    st.stop()
latest_date = snapshot.latest_date
latest_factors = snapshot.factors.loc[latest_date]
latest_decision = snapshot.decisions.loc[latest_date]
paper = PaperLedger(config["risk"], ROOT / "outputs" / "paper")
paper_summary = paper.summary(float(snapshot.market.loc[latest_date, "Close"]))
health = evaluate_health(
    snapshot,
    config,
    paper_output_dir=ROOT / "outputs" / "paper",
)
scorecard = load_json(ROOT / "outputs" / "scorecard.json", {})
cost_sensitivity = load_json(ROOT / "outputs" / "cost_sensitivity.json", [])
ablation = load_json(ROOT / "outputs" / "ablation.json", [])
equity_path = ROOT / "outputs" / "equity_curve.csv"
trades_path = ROOT / "outputs" / "trades.csv"
backtest_equity = (
    pd.read_csv(equity_path, parse_dates=["date"]).set_index("date")
    if equity_path.exists()
    else pd.DataFrame()
)
backtest_trades = (
    pd.read_csv(trades_path, parse_dates=["entry_date", "exit_date"])
    if trades_path.exists()
    else pd.DataFrame()
)
factor_diagnostics = calculate_factor_diagnostics(snapshot.market, snapshot.factors)
backtest_diagnostics = analyze_backtest(
    snapshot.market, backtest_equity, backtest_trades, scorecard, snapshot.factors
)
research_findings = learning_insights(
    factor_diagnostics,
    backtest_diagnostics,
    ablation,
    cost_sensitivity,
)

st.markdown(
    f"<div class='eyebrow'>HISTORICAL RESEARCH + PAPER MONITORING</div>",
    unsafe_allow_html=True,
)
st.title("Five-Factor Trading Research Terminal")
st.caption(
    f"{config['symbol']} · benchmark {config['benchmark']} · "
    f"latest completed session {latest_date.date()} · source {snapshot.source}"
)

tabs = st.tabs(
    [
        "Overview",
        "Factor Intelligence",
        "Backtest Lab",
        "Paper Trading",
        "Risk Monitor",
        "AI Evaluator",
    ]
)

with tabs[0]:
    page_guide("Overview")
    signal_class = {
        "BUY": "signal-buy",
        "SELL": "signal-sell",
        "STAY OUT": "signal-neutral",
    }.get(str(latest_decision["action"]), "signal-neutral")
    top = st.columns([1.25, 1, 1, 1, 1])
    with top[0]:
        st.markdown(
            f"<div class='terminal-card'><div class='eyebrow'>LATEST DECISION</div>"
            f"<div class='{signal_class}'>{latest_decision['action']}</div>"
            f"<small>{latest_decision['reason']}</small></div>",
            unsafe_allow_html=True,
        )
    top[1].metric("Composite score", f"{latest_decision['score']:.3f}")
    top[2].metric("Paper equity", f"₹{paper_summary['equity']:,.0f}")
    top[3].metric(
        "Paper total P&L",
        f"₹{paper_summary['realized_pnl'] + paper_summary['unrealized_pnl']:,.0f}",
    )
    top[4].metric("System health", health["overall"])

    if snapshot.warnings:
        st.warning(" · ".join(snapshot.warnings))
    if snapshot.stale:
        st.warning(
            "Data is labelled stale. The application is showing the last completed "
            "cached candle, not an intraday quote."
        )

    overview = st.columns([1.4, 1])
    with overview[0]:
        fig = go.Figure()
        market_with_sma = snapshot.market.assign(
            SMA_100=snapshot.market["Close"].rolling(100, min_periods=100).mean()
        )
        recent = market_with_sma.tail(260)
        fig.add_trace(
            go.Scatter(
                x=recent.index,
                y=recent["Close"],
                name="Daily close",
                line={"color": "#38bdf8", "width": 1.8},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=recent.index,
                y=recent["SMA_100"],
                name="100-day average",
                line={"color": "#f59e0b", "width": 2, "dash": "dash"},
                connectgaps=False,
            )
        )
        fig.update_layout(
            title="Latest market context",
            height=420,
            paper_bgcolor="#0d1b2e",
            plot_bgcolor="#0d1b2e",
            font={"color": "#cbd5e1"},
            margin={"l": 35, "r": 20, "t": 55, "b": 35},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
            xaxis_title="Completed trading session",
            yaxis_title="Adjusted price (₹)",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Blue is the completed daily closing price. Amber is the average closing "
            "price over the previous 100 sessions. A close above its 100-day average "
            "is one trend condition used by the regime factor; the line alone is not "
            "a buy recommendation."
        )
    with overview[1]:
        strategy = scorecard.get("strategy", {})
        benchmark = scorecard.get("niftybees_buy_hold", {})
        st.subheader("Historical evidence")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Portfolio": "Strategy", **metric_row(strategy, (
                        "total_return", "sharpe_ratio", "max_drawdown"
                    ))},
                    {"Portfolio": "NIFTYBEES", **metric_row(benchmark, (
                        "total_return", "sharpe_ratio", "max_drawdown"
                    ))},
                ]
            ).style.format(
                {
                    "total_return": "{:.2%}",
                    "sharpe_ratio": "{:.2f}",
                    "max_drawdown": "{:.2%}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption("Historical backtest remains separate from the paper ledger.")
        strategy = scorecard.get("strategy", {})
        niftybees = scorecard.get("niftybees_buy_hold", {})
        if strategy and niftybees:
            gap = float(strategy.get("total_return", 0.0)) - float(
                niftybees.get("total_return", 0.0)
            )
            if gap < 0:
                st.error(
                    f"The strategy's historical return trails NIFTYBEES by "
                    f"{abs(gap):.2%}. The current BUY/SELL label is therefore a "
                    "rule output, not evidence of a proven market edge."
                )
        status_frame = pd.DataFrame(health["checks"])
        st.dataframe(
            status_frame[["name", "status", "explanation"]],
            width="stretch",
            hide_index=True,
        )

with tabs[1]:
    page_guide("Factor Intelligence")
    st.subheader("Latest five-factor intelligence")
    factor_rows = []
    for name in FACTOR_COLUMNS:
        value = float(latest_factors[name])
        weight = float(config["weights"][name])
        centered = (value - 0.5) * weight
        reliability = factor_diagnostics.loc[
            factor_diagnostics["factor"] == name
        ].iloc[0]
        factor_rows.append(
            {
                "Factor": name,
                "Score": value,
                "Weight": weight,
                "Weighted contribution": value * weight,
                "Around-neutral contribution": centered,
                "Signal effect": (
                    "Supports BUY composite"
                    if centered > 0
                    else "Weakens BUY composite"
                    if centered < 0
                    else "Neutral"
                ),
                "Current meaning": factor_interpretation(name, value),
                "20-day observed IC": reliability["ic_20d"],
                "Calculation": FACTOR_DEFINITIONS[name]["calculation"],
                "Limitation": FACTOR_DEFINITIONS[name]["limitation"],
            }
        )
    factor_frame = pd.DataFrame(factor_rows)
    left, right = st.columns([1.25, 1])
    with left:
        fig = go.Figure(
            go.Bar(
                x=factor_frame["Around-neutral contribution"],
                y=factor_frame["Factor"],
                orientation="h",
                marker_color=[
                    "#22c55e" if value >= 0 else "#ef4444"
                    for value in factor_frame["Around-neutral contribution"]
                ],
            )
        )
        fig.update_layout(
            title="Decision contribution around neutral",
            height=430,
            paper_bgcolor="#0d1b2e",
            plot_bgcolor="#0d1b2e",
            font={"color": "#cbd5e1"},
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        st.dataframe(
            factor_frame.style.format(
                {
                    "Score": "{:.3f}",
                    "Weight": "{:.2f}",
                    "Weighted contribution": "{:.3f}",
                    "Around-neutral contribution": "{:+.3f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "IC means rank association between the factor and a future 20-session "
            "return in the available history. It is descriptive and can change "
            "out of sample; it is not a win probability."
        )
        selected_factor = st.selectbox(
            "Factor explanation",
            FACTOR_COLUMNS,
            format_func=lambda value: value.replace("_", " ").title(),
        )
        selected = factor_frame.loc[
            factor_frame["Factor"] == selected_factor
        ].iloc[0]
        st.info(
            f"**What the score means:** {selected['Current meaning']}\n\n"
            f"**How it was calculated:** {selected['Calculation']}\n\n"
            f"**Current composite effect:** {selected['Signal effect']} with "
            f"{selected['Weighted contribution']:.3f} weighted contribution.\n\n"
            f"**Historical reliability:** observed 20-day rank association "
            f"{number(selected['20-day observed IC'], 3)}; this does not prove "
            "future predictive value.\n\n"
            f"**Limitation:** {selected['Limitation']}"
        )
    corr = snapshot.factors[FACTOR_COLUMNS].tail(756).corr()
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("### Three-year factor correlation")
        st.dataframe(corr.style.background_gradient(cmap="RdBu_r"), width="stretch")
    with c2:
        st.markdown("### Controlled ablation evidence")
        if ablation:
            af = pd.DataFrame(ablation)
            columns = [
                column
                for column in [
                    "scenario",
                    "total_return",
                    "sharpe_ratio",
                    "max_drawdown",
                    "trade_count",
                ]
                if column in af
            ]
            st.dataframe(
                af[columns].style.format(
                    {
                        "total_return": "{:.2%}",
                        "sharpe_ratio": "{:.2f}",
                        "max_drawdown": "{:.2%}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Run scripts/run_ablation.py --offline to generate ablation.")

with tabs[2]:
    page_guide("Backtest Lab")
    st.subheader("Backtest evidence")
    strategy_metrics = scorecard.get("strategy", {})
    asset_metrics = scorecard.get("niftybees_buy_hold", {})
    index_metrics = scorecard.get("nifty50_buy_hold", {})
    if strategy_metrics:
        metrics = st.columns(5)
        metrics[0].metric("Strategy return", percent(strategy_metrics.get("total_return")))
        metrics[1].metric(
            "NIFTYBEES return", percent(asset_metrics.get("total_return"))
        )
        metrics[2].metric(
            "Return gap",
            percent(
                float(strategy_metrics.get("total_return", 0.0))
                - float(asset_metrics.get("total_return", 0.0))
            ),
        )
        metrics[3].metric("Sharpe", number(strategy_metrics.get("sharpe_ratio"), 2))
        metrics[4].metric(
            "Maximum drawdown", percent(strategy_metrics.get("max_drawdown"))
        )
        st.caption(
            "Return gap is the strategy's return minus same-window NIFTYBEES "
            "buy-and-hold. A negative gap means the strategy captured less upside "
            "than simply holding the product."
        )
    if not backtest_equity.empty:
        equity = backtest_equity
        drawdown = pd.to_numeric(equity["drawdown"], errors="coerce")
        equity_fig = go.Figure(
            go.Scatter(x=equity.index, y=equity["equity"], name="Strategy")
        )
        benchmark_close = snapshot.market["Close"].reindex(equity.index).dropna()
        total_cost_bps = 2.0 * (
            float(config["risk"]["commission_bps"])
            + float(config["risk"]["stt_bps"])
            + float(config["risk"]["slippage_bps"])
        )
        benchmark_curve = buy_and_hold_curve(
            benchmark_close,
            float(config["risk"]["initial_capital"]),
            total_cost_bps,
        )
        equity_fig.add_trace(
            go.Scatter(
                x=benchmark_curve.index,
                y=benchmark_curve["equity"],
                name="NIFTYBEES buy-and-hold",
                line={"dash": "dash"},
            )
        )
        equity_fig.update_layout(
            title="Same-window capital: strategy versus NIFTYBEES",
            height=360,
            paper_bgcolor="#0d1b2e",
            plot_bgcolor="#0d1b2e",
            font={"color": "#cbd5e1"},
        )
        drawdown_fig = go.Figure(
            go.Scatter(
                x=drawdown.index,
                y=drawdown * 100.0,
                fill="tozeroy",
                name="Drawdown %",
                line={"color": "#ef4444"},
            )
        )
        drawdown_fig.update_layout(
            title="Historical drawdown",
            height=300,
            paper_bgcolor="#0d1b2e",
            plot_bgcolor="#0d1b2e",
            font={"color": "#cbd5e1"},
        )
        st.plotly_chart(equity_fig, width="stretch")
        st.caption(
            "Both lines start with the same capital on the same dates. The benchmark "
            "applies the configured entry/exit cost assumption but otherwise remains "
            "fully invested."
        )
        st.plotly_chart(drawdown_fig, width="stretch")
        diagnostic_cols = st.columns(4)
        diagnostic_cols[0].metric(
            "Time in market", percent(backtest_diagnostics.get("exposure_pct"))
        )
        diagnostic_cols[1].metric(
            "Completed trades", int(backtest_diagnostics.get("trade_count", 0))
        )
        diagnostic_cols[2].metric(
            "Total trade costs",
            f"₹{backtest_diagnostics.get('total_costs', 0.0):,.0f}",
        )
        diagnostic_cols[3].metric(
            "Return while out of market",
            percent(backtest_diagnostics.get("missed_market_return")),
        )
        st.caption(
            "‘Return while out of market’ compounds NIFTYBEES movement on sessions "
            "when the strategy held no position. It identifies opportunity cost but "
            "does not mean every missed move was safely tradable."
        )
        entry_cols = st.columns(3)
        entry_cols[0].metric(
            "BUYs with negative 20-day market return",
            percent(backtest_diagnostics.get("negative_20d_entry_pct")),
        )
        entry_cols[1].metric(
            "Market rose but trade lost",
            int(backtest_diagnostics.get("positive_market_negative_trade", 0)),
        )
        entry_cols[2].metric(
            "Cost / final capital proxy",
            percent(backtest_diagnostics.get("cost_drag_pct_initial")),
        )
        st.caption(
            "These diagnostics separate entry timing, realized path behavior, and "
            "cost impact. A market gain during a losing trade is evidence of a "
            "possible exit/path problem—not proof that a different exit will win."
        )
        exits = backtest_diagnostics.get("exit_attribution")
        if isinstance(exits, pd.DataFrame) and not exits.empty:
            exit_plot = go.Figure(
                go.Bar(
                    x=exits["exit_reason"],
                    y=exits["net_pnl"],
                    marker_color=[
                        "#22c55e" if value >= 0 else "#ef4444"
                        for value in exits["net_pnl"]
                    ],
                )
            )
            exit_plot.update_layout(
                title="Net P&L attributed to each exit reason",
                height=330,
                paper_bgcolor="#0d1b2e",
                plot_bgcolor="#0d1b2e",
                font={"color": "#cbd5e1"},
                yaxis_title="Net P&L (₹)",
            )
            st.plotly_chart(exit_plot, width="stretch")
            st.caption(
                "This chart attributes completed-trade net P&L to the condition that "
                "closed the trade. It can reveal an exit problem, but it does not by "
                "itself prove that a different exit would improve future results."
            )
        regimes = backtest_diagnostics.get("regime_attribution")
        if isinstance(regimes, pd.DataFrame) and not regimes.empty:
            regime_labels = {
                0.0: "0: neither favorable",
                0.5: "0.5: one favorable",
                1.0: "1: both favorable",
            }
            regimes = regimes.assign(
                condition=regimes["entry_regime"].map(regime_labels)
            )
            regime_plot = go.Figure(
                go.Bar(
                    x=regimes["condition"],
                    y=regimes["net_pnl"],
                    marker_color=[
                        "#22c55e" if value >= 0 else "#ef4444"
                        for value in regimes["net_pnl"]
                    ],
                    text=[
                        f"{row.trades} trades, {row.win_rate:.1%} win"
                        for row in regimes.itertuples()
                    ],
                    textposition="outside",
                )
            )
            regime_plot.update_layout(
                title="Trade P&L by market-regime state at entry",
                height=330,
                paper_bgcolor="#0d1b2e",
                plot_bgcolor="#0d1b2e",
                font={"color": "#cbd5e1"},
                yaxis_title="Net P&L (₹)",
            )
            st.plotly_chart(regime_plot, width="stretch")
            st.caption(
                "Regime is the existing factor: 0 means neither benchmark trend nor "
                "low-volatility condition, 0.5 means one, and 1 means both. This "
                "descriptive breakdown shows where completed trades performed, not "
                "which future regime is best."
            )
    if not backtest_trades.empty:
        trades = backtest_trades
        st.markdown("### Trade history")
        st.dataframe(trades, width="stretch", hide_index=True)
    st.markdown("### Transaction-cost sensitivity")
    if cost_sensitivity:
        costs = pd.DataFrame(cost_sensitivity)
        st.dataframe(
            costs[
                [
                    "round_trip_bps",
                    "total_return",
                    "sharpe_ratio",
                    "max_drawdown",
                    "trade_count",
                ]
            ].style.format(
                {
                    "total_return": "{:.2%}",
                    "sharpe_ratio": "{:.2f}",
                    "max_drawdown": "{:.2%}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    st.info(
        "Historical train/validation/test evidence is not combined with the paper "
        "trading ledger."
    )

    st.markdown("## Learning from Mistakes / Research Insights")
    st.caption(
        "Measured observations are calculated from existing reports. Possible "
        "explanations are hypotheses and do not change the strategy."
    )
    for item in research_findings:
        with st.expander(
            f"{item['type']}: {item['observation']}", expanded=False
        ):
            st.markdown(
                f"**Observation**  \n{item['observation']}\n\n"
                f"**Evidence**  \n{item['evidence']}\n\n"
                f"**Possible explanation (hypothesis)**  \n{item['explanation']}\n\n"
                f"**Suggested investigation**  \n{item['investigation']}\n\n"
                f"**Validation rule**  \n{item['validation']}"
            )
    st.warning(
        "No item above is an automatic improvement. A candidate change must be "
        "tested on validation data, remain cost-aware, and pass a locked unseen "
        "test before it is described as learned or improved."
    )

with tabs[3]:
    page_guide("Paper Trading")
    st.subheader("Paper trading ledger")
    st.warning(
        "Local runs persist paper state under outputs/paper. On Streamlit "
        "Community Cloud, filesystem state is temporary and may reset after a "
        "restart, redeploy, or platform recycle. It is not a durable account ledger."
    )
    pcols = st.columns(4)
    pcols[0].metric("Equity", f"₹{paper_summary['equity']:,.2f}")
    pcols[1].metric("Cash", f"₹{paper_summary['cash']:,.2f}")
    pcols[2].metric("Realised P&L", f"₹{paper_summary['realized_pnl']:,.2f}")
    pcols[3].metric("Unrealised P&L", f"₹{paper_summary['unrealized_pnl']:,.2f}")
    st.caption(
        f"Last processed session: {paper_summary['last_processed_session'] or 'none'}"
    )
    st.info(
        "Paper state is evaluated forward from new completed sessions. `BUY` and "
        "`SELL` are queued at close and can fill only at the next session open. "
        "A `STAY OUT` signal does not force an existing position to exit; it means "
        "no new entry is generated unless another exit rule applies."
    )
    if st.button("Record decision / advance paper ledger"):
        if paper.state["last_processed_session"] is None:
            added = paper.initialize(snapshot, config)
            st.success("Paper ledger initialized." if added else "Ledger already initialized.")
        else:
            record = decision_record(snapshot, config)
            result = paper.process_session(
                snapshot.latest_date,
                snapshot.market.loc[snapshot.latest_date],
                record,
            )
            if result["processed"]:
                st.success("New session processed at its next-open assumption.")
            else:
                st.info(f"No new session processed: {result['reason']}")
        st.rerun()
    if paper_summary["position"]:
        st.markdown("### Open position")
        st.json(paper_summary["position"])
    history = pd.DataFrame(paper.decision_history())
    if not history.empty:
        history = history.sort_values("trading_session", ascending=False)
        st.markdown("### Decision history")
        st.dataframe(
            history[
                [
                    "trading_session",
                    "action",
                    "score",
                    "source",
                    "stale",
                    "reason",
                    "input_reference",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
    paper_trades = paper.trades()
    st.markdown("### Closed paper trades")
    st.dataframe(paper_trades, width="stretch", hide_index=True)
    st.markdown("### Decision-to-next-session outcomes")
    st.dataframe(paper.decision_outcomes(), width="stretch", hide_index=True)
    st.markdown("### Paper equity history")
    st.dataframe(paper.equity_history(), width="stretch", hide_index=True)

with tabs[4]:
    page_guide("Risk Monitor")
    st.subheader("Deterministic risk monitor")
    st.metric("Overall health", health["overall"])
    risk_colors = {
        "HEALTHY": "#22c55e",
        "WARNING": "#f59e0b",
        "ERROR": "#ef4444",
    }
    for item in health["checks"]:
        status = str(item["status"])
        color = risk_colors.get(status, "#94a3b8")
        name = html.escape(str(item["name"]).replace("_", " ").title())
        explanation = html.escape(str(item["explanation"]))
        st.markdown(
            f"""
<div style="display:grid;grid-template-columns:190px 105px 1fr;gap:12px;
align-items:center;padding:12px 14px;margin-bottom:7px;
background:#0d1b2e;border:1px solid #20324d;border-radius:8px;">
  <strong>{name}</strong>
  <span style="background:{color}22;color:{color};border:1px solid {color}55;
  border-radius:999px;padding:4px 9px;text-align:center;font-weight:700;">
  {status}</span>
  <span style="color:#cbd5e1;">{explanation}</span>
</div>
""",
            unsafe_allow_html=True,
        )
    c1, c2, c3 = st.columns(3)
    equity = float(paper_summary["equity"])
    c1.metric(
        "Overall loss remaining",
        f"{max(0.0, equity / config['risk']['initial_capital'] - (1 - config['risk']['max_total_loss_pct'])):.1%}",
    )
    c2.metric(
        "Exposure",
        f"{paper_summary['market_value'] / max(equity, 1):.1%}",
    )
    c3.metric(
        "Stop / target",
        f"{config['risk']['stop_loss_pct']:.0%} / {config['risk']['profit_target_pct']:.0%}",
    )
    st.warning(
        "Known historical data issue: Yahoo Finance temporarily reported "
        "2019-12-19 through 2019-12-20 at approximately one-tenth of the adjacent "
        "price. Raw data remains unchanged; the processed correction is explicitly "
        "configured and documented. Backtest interpretation must retain this warning."
    )

with tabs[5]:
    page_guide("AI Evaluator")
    st.subheader("Contextual research assistant")
    context = build_ai_context(
        snapshot,
        health,
        paper_summary,
        outputs_dir=ROOT / "outputs",
    )
    context["research_insights"] = research_findings
    st.markdown("### Deterministic research brief")
    st.caption(
        "This brief is calculated locally and remains available whether or not Groq "
        "works. It is not an LLM opinion."
    )
    priority_findings = research_findings[:3]
    if priority_findings:
        for finding in priority_findings:
            st.warning(
                f"**{finding['observation']}**\n\n"
                f"Evidence: {finding['evidence']}\n\n"
                f"Next investigation: {finding['investigation']}"
            )
    else:
        st.info("No diagnostics are available until research reports are generated.")
    st.markdown(
        f"**Current operational status:** {health['overall']}. "
        f"Latest measured decision: {latest_decision['action']} with composite "
        f"score {latest_decision['score']:.3f} on {latest_date.date()}."
    )
    st.caption(
        "The brief deliberately preserves negative benchmark evidence. A BUY label "
        "does not mean the historical strategy is profitable."
    )
    if not groq_api_key:
        st.info(
            "Groq is not configured. The deterministic brief above remains "
            "complete; chat uses the local measured fallback. On Streamlit Cloud, "
            "configure the key in App settings → Secrets."
        )
    st.markdown("### Optional follow-up chat")
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input(
        "Ask about health, the latest BUY/SELL/STAY OUT decision, or backtest evidence"
    )
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Evaluating structured application context..."):
                response = evaluate_question(
                    question,
                    context,
                    api_key=groq_api_key,
                    model=groq_model,
                )
                st.markdown(response["answer"])
                st.caption(f"Mode: {response['mode']}")
        st.session_state.chat_history.append(
            {"role": "assistant", "content": response["answer"]}
        )

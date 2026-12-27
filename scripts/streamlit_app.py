#!/usr/bin/env python
"""Professional, offline-first trading research dashboard."""

from __future__ import annotations

import hashlib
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


def status_color(status: str) -> str:
    return {"HEALTHY": "#22c55e", "WARNING": "#f59e0b", "ERROR": "#ef4444"}.get(
        status, "#94a3b8"
    )


def metric_row(metrics: dict, keys: tuple[str, ...]) -> dict:
    return {key: metrics.get(key) for key in keys}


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
        "groq_configured": bool(os.getenv("GROQ_API_KEY")),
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
        recent = snapshot.market.tail(260)
        fig.add_trace(go.Scatter(x=recent.index, y=recent["Close"], name="Close"))
        fig.add_trace(
            go.Scatter(
                x=recent.index,
                y=recent["Close"].rolling(100).mean(),
                name="SMA 100",
                line={"dash": "dash"},
            )
        )
        fig.update_layout(
            title="Latest market context",
            height=420,
            paper_bgcolor="#0d1b2e",
            plot_bgcolor="#0d1b2e",
            font={"color": "#cbd5e1"},
            margin={"l": 35, "r": 20, "t": 55, "b": 35},
        )
        st.plotly_chart(fig, width="stretch")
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
        status_frame = pd.DataFrame(health["checks"])
        st.dataframe(
            status_frame[["name", "status", "explanation"]],
            width="stretch",
            hide_index=True,
        )

with tabs[1]:
    st.subheader("Latest five-factor intelligence")
    factor_rows = []
    for name in FACTOR_COLUMNS:
        value = float(latest_factors[name])
        weight = float(config["weights"][name])
        factor_rows.append(
            {
                "Factor": name,
                "Score": value,
                "Weight": weight,
                "Weighted contribution": value * weight,
                "Around-neutral contribution": (value - 0.5) * weight,
                "Interpretation": FACTOR_HELP[name],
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
    st.subheader("Backtest evidence")
    equity_path = ROOT / "outputs" / "equity_curve.csv"
    trades_path = ROOT / "outputs" / "trades.csv"
    if equity_path.exists():
        equity = pd.read_csv(equity_path, parse_dates=["date"]).set_index("date")
        drawdown = pd.to_numeric(equity["drawdown"], errors="coerce")
        equity_fig = go.Figure(
            go.Scatter(x=equity.index, y=equity["equity"], name="Strategy")
        )
        equity_fig.update_layout(
            title="Historical strategy equity",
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
        st.plotly_chart(drawdown_fig, width="stretch")
    if trades_path.exists():
        trades = pd.read_csv(trades_path)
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

with tabs[3]:
    st.subheader("Paper trading ledger")
    pcols = st.columns(4)
    pcols[0].metric("Equity", f"₹{paper_summary['equity']:,.2f}")
    pcols[1].metric("Cash", f"₹{paper_summary['cash']:,.2f}")
    pcols[2].metric("Realised P&L", f"₹{paper_summary['realized_pnl']:,.2f}")
    pcols[3].metric("Unrealised P&L", f"₹{paper_summary['unrealized_pnl']:,.2f}")
    st.caption(
        f"Last processed session: {paper_summary['last_processed_session'] or 'none'}"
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
    st.subheader("Deterministic risk monitor")
    st.metric("Overall health", health["overall"])
    risk_checks = pd.DataFrame(health["checks"])
    risk_checks["color"] = risk_checks["status"].map(status_color)
    st.dataframe(risk_checks, width="stretch", hide_index=True)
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
    st.subheader("Read-only AI evaluator")
    if not os.getenv("GROQ_API_KEY"):
        st.info(
            "GROQ_API_KEY is not configured. Deterministic health and measured "
            "metrics remain available; no LLM answer will be generated."
        )
    context = build_ai_context(
        snapshot,
        health,
        paper_summary,
        outputs_dir=ROOT / "outputs",
    )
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
                response = evaluate_question(question, context)
                st.markdown(response["answer"])
                st.caption(f"Mode: {response['mode']}")
        st.session_state.chat_history.append(
            {"role": "assistant", "content": response["answer"]}
        )

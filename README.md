# Dumroo Hackathon 2026: Five-Factor Trading Decision System

A deterministic, long-only research system for `NIFTYBEES.NS` against `^NSEI`.
It uses no machine learning, LLM inference, or deep-learning model in the trading
decision loop.

## Factors

1. **Trend Persistence**: 60% 63-day and 40% 126-day momentum, each calculated
   after skipping the latest five days and converted to a causal rolling rank.
2. **Market Regime**: NIFTY 50 above SMA(100), paired with 20-day realized
   volatility at or below its rolling 75th percentile.
3. **Inverse Volatility**: inverse causal percentile rank of annualized 20-day
   asset volatility.
4. **Volume-Confirmed Accumulation**: log up-volume/down-volume ratio over 20
   days, bounded from causal historical 5th/95th percentiles.
5. **Overnight-to-Intraday Drift**: cumulative 20-day difference between
   overnight and intraday log returns, similarly bounded.

Fixed weights are `0.30, 0.25, 0.15, 0.15, 0.15`. A zero-valued regime closes
the entry gate. Scores above the buy threshold produce `BUY`, below the sell
threshold produce `SELL`, and the middle band produces `STAY OUT`.

## Setup

Python 3.11+ is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Edit [config/strategy.yaml](config/strategy.yaml) to change symbols, thresholds,
costs, risk limits, or chronological split proportions.

## Run

```bash
python scripts/run_backtest.py --split train
python scripts/run_backtest.py --split val
python scripts/run_backtest.py --split test
python scripts/run_backtest.py --split full --offline
python scripts/run_ablation.py --offline
python scripts/run_cost_sensitivity.py
streamlit run scripts/streamlit_app.py
python scripts/refresh_paper.py --offline
```

The Streamlit research terminal is offline-first and opens at
`http://localhost:8501`. It contains Overview, Factor Intelligence, Backtest Lab,
Paper Trading, Risk Monitor, and AI Evaluator sections.

Omit `--offline` for a `yfinance` download with exponential retry. Successful
downloads are cached in `data/raw` and `data/processed`. If the network fails,
the loader transparently reads processed Parquet first and CSV second. Offline
mode never attempts a network call. Populate
`data/processed/NIFTYBEES_NS.csv` and `data/processed/NSEI.csv` (or their
Parquet equivalents) for a portable offline demonstration.

## Execution and risk

Signals use the close at `t` and fill at the next session's open (`t+1`).
Slippage, commission, and STT basis points apply to every buy and sell. Position
size is the minimum permitted by cash, maximum allocation, and the configured
loss budget. Fixed stop-loss/profit-target levels are checked at the next
session. The per-episode drawdown breaker stops new exposure and schedules an
exit for a 21-session cooling period, while a 15% overall capital loss stop is
permanent. The engine is strictly long-only. Open positions are marked to market at a split
boundary and are not force-filled at the final close; all recorded completed
trades therefore retain the next-open execution convention.

Chronological splits are formed after factors are computed on the full history,
allowing validation and test rows to retain the lookback they need without
random shuffling or future feature values. Rules are intended to be selected
using train/validation only; the test split should remain locked.

## Outputs

- `outputs/metrics.json`
- `outputs/trades.csv`
- `outputs/equity_curve.csv`
- `outputs/charts/equity_curve.png`
- `outputs/charts/drawdown.png`
- `outputs/charts/monthly_returns.png`
- `outputs/ablation.csv` and `outputs/ablation.json`
- `outputs/scorecard.json`
- `outputs/cost_sensitivity.json`
- `outputs/baseline_raw/` — original, unmodified failing baseline
- `Dumroo_One_Page_Design.pdf`

Paper-monitoring state is intentionally separate:

- `outputs/paper/decision_history.jsonl`
- `outputs/paper/portfolio_state.json`
- `outputs/paper/paper_trades.csv`
- `outputs/paper/paper_equity.csv`
- `outputs/paper/decision_outcomes.csv`

It never reads from or writes to `outputs/baseline_raw`.

The original baseline is deliberately preserved. The current processed replay
applies one documented, idempotent 10× correction to the temporary 19–20 Dec
2019 Yahoo Finance NIFTYBEES price discontinuity; raw data is not overwritten.
Even after correction, the strategy remains weaker than buy-and-hold and the
submission reports that limitation honestly.

Metrics include total return, CAGR, periodic profit and target attainment,
win rate, maximum drawdown, recovery duration, Sharpe/Sortino, profit factor,
volatility, time in market, and same-window benchmark comparison.

## Tests and submission artifacts

```bash
python -m unittest discover -s tests -v
python scripts/generate_submission_pdf.py
```

The required one-page design/limits/AI-log document is generated as
`Dumroo_One_Page_Design.pdf`. Reproducibility details and the AI log are under
`docs/`.

## Architecture

The research platform remains a small Python monolith:

- `src/data_loader.py`: Yahoo Finance/yfinance download and cache fallback
- `src/factors.py`: five causal factor calculations
- `src/decision_engine.py`: unchanged BUY / SELL / STAY OUT rules
- `src/risk_manager.py`: sizing, fill costs, stops, and risk limits
- `src/backtester.py`: historical-only chronological simulation
- `src/monitoring.py`: latest completed daily snapshot and deduplicated decisions
- `src/paper_trading.py`: separate paper-trading state and next-session fills
- `src/system_health.py`: deterministic HEALTHY/WARNING/ERROR checks
- `src/ai_evaluator.py`: read-only grounded Groq evaluation with fallback
- `scripts/streamlit_app.py`: UI only; it reuses the modules above

## Daily refresh and paper workflow

1. Use **Refresh completed daily data** in the dashboard or run:
   `python scripts/refresh_paper.py`.
2. The provider is Yahoo Finance through `yfinance`. Only completed daily candles
   are used; the latest row is never described as an intraday price.
3. If Yahoo is unavailable, cached Parquet/CSV data is shown with a stale label.
4. The latest factors and decision are recalculated with the existing engine.
5. Each instrument/session gets one decision ID. Repeated refreshes are ignored.
6. A signal generated at close `t` remains pending until session `t+1`, where it
   is simulated at the next open with existing costs/slippage.
7. Stop, target, and risk checks update the separate ledger. Historical output
   files are not modified.

## AI evaluator

Set a server-side environment variable only:

```powershell
$env:GROQ_API_KEY="<your-key>"
$env:GROQ_MODEL="llama-3.3-70b-versatile"  # optional
```

The key is never included in frontend code, application context, logs, or
exports. If `GROQ_API_KEY` is absent or the request fails, the UI reports the
failure and uses deterministic measured health/metrics. The evaluator cannot
modify rules, data, risk controls, or execution state.

Suggested questions:

- “Is the application functioning correctly?”
- “Why was the latest BUY/SELL/STAY OUT generated?”
- “Which factor is weakest in the ablation report?”
- “What should we investigate next?”

## Demo

1. Start `streamlit run scripts/streamlit_app.py`.
2. Open `http://localhost:8501`.
3. Show Overview: freshness, current decision, P&L, and health.
4. Open Factor Intelligence: scores, contributions, correlations, and ablation.
5. Open Backtest Lab: strategy/benchmark, drawdown, trades, and cost sensitivity.
6. Open Paper Trading and record/advance the ledger.
7. Open Risk Monitor, then ask the AI Evaluator for a health assessment.

For a complete beginner walkthrough, including startup commands and an
explanation of every dashboard section, see
`application_user_guide.md`.

A shareable WebM and its Playwright script are produced for submission. A local
URL is suitable for an on-machine live demo; a public deployment is needed only
if the portal requires a URL accessible from another network.

## Interpretation caveat

These rules describe historical research rather than a promise of future
returns. Costs and fills are simplified; pre-production use should add exchange
holidays, corporate-action verification, and execution-quality analysis.


# Dumroo Trading Research Platform — User Guide

## 1. What This Application Does

This is a paper-trading and historical research application for:

- Instrument: `NIFTYBEES.NS`
- Benchmark: `^NSEI`
- Market data source: Yahoo Finance through `yfinance`
- Trading mode: paper trading only
- Decision output: `BUY`, `SELL`, or `STAY OUT`

It does not connect to a broker, place orders, or use intraday prices.

## 2. Start the Application

Open PowerShell in the project folder:

```powershell
cd C:\path\to\QuantPulse
```

Create and activate a virtual environment if this is the first run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

With `uv`, use:

```powershell
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Run the dashboard:

```powershell
python -m streamlit run scripts\streamlit_app.py
```

Open:

```text
http://localhost:8501
```

Stop the application with `Ctrl+C` in the PowerShell window.

## 3. Optional Groq AI Evaluator Setup

Create a local `.env` file in the project root:

```env
GROQ_API_KEY=your_new_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_DISABLED=false
```

The Streamlit application loads `GROQ_API_KEY` and `GROQ_MODEL` from this file
automatically. Values already set in PowerShell take precedence.

Alternatively, set the values in the current PowerShell session:

```powershell
$env:GROQ_API_KEY="<your-groq-api-key>"
$env:GROQ_MODEL="llama-3.3-70b-versatile"
python -m streamlit run scripts\streamlit_app.py
```

Use a current, private key. Do not commit the key or place it in screenshots,
README files, or source code. If the key was shared in chat or an editor, revoke
and replace it.

If no key is configured, deterministic system monitoring still works and the AI
panel explains that Groq is unavailable.

Set `GROQ_DISABLED=1` to force the deterministic evaluator without deleting a
local `.env` file.

An HTTP 401/403 means Groq rejected the key/account. Create or rotate a key and
confirm that the account has API access. The application continues with measured
deterministic results rather than fabricating an AI response.

## 4. Recommended First-Run Tour

### 4.1 Overview

Start here to answer:

- Is the data current?
- What is the latest signal?
- What is the composite factor score?
- What is the paper portfolio worth?
- Is the platform HEALTHY, WARNING, or ERROR?

The page also shows a recent NIFTYBEES price chart, SMA 100, historical benchmark
comparison, and the health-check table.

Important: a cached observation is not a live quote. If the dashboard says the
data is stale, it is showing the last completed cached daily candle.

### 4.2 Refresh Completed Daily Data

Use **Refresh completed daily data** in the left sidebar.

The workflow:

1. Requests completed daily OHLCV data from Yahoo Finance through `yfinance`.
2. Excludes an incomplete current NSE session.
3. Validates OHLC consistency and applies only documented data-quality rules.
4. Recalculates all five factors.
5. Generates the latest BUY, SELL, or STAY OUT decision.
6. Shows a stale-cache warning if the provider is unavailable.

For a command-line offline refresh:

```powershell
python scripts\refresh_paper.py --offline
```

For a provider refresh with cache fallback:

```powershell
python scripts\refresh_paper.py
```

The refresh command never fabricates a missing candle.

## 5. Factor Intelligence

Open the **Factor Intelligence** tab to inspect:

- Each factor's latest score from 0 to 1
- Configured fixed weight
- Weighted contribution
- Positive or negative distance from neutral
- A plain-language explanation of each factor
- Three-year factor correlations
- Leave-one-factor-out ablation results

The five factors are:

1. **Trend Persistence** — blended 63-day and 126-day momentum with a recent
   five-day exclusion.
2. **Market Regime** — NIFTY trend and volatility conditions.
3. **Inverse Volatility** — higher scores represent calmer rolling conditions.
4. **Volume Accumulation** — up-day volume compared with down-day volume.
5. **Overnight Drift** — accumulated overnight movement compared with intraday
   movement.

This tab explains the existing strategy. It does not provide controls to
silently change factor weights or thresholds.

## 6. Backtest Lab

Open **Backtest Lab** to inspect historical-only evidence:

- Strategy equity curve
- Drawdown chart
- Completed historical trades
- Entry and exit reasons
- Transaction-cost sensitivity
- CAGR, Sharpe, win rate, drawdown, and profit factor in generated reports

This tab is separate from paper trading. Do not interpret paper P&L as a
historical backtest result.

Useful commands:

```powershell
python scripts\run_backtest.py --split train --offline
python scripts\run_backtest.py --split val --offline
python scripts\run_backtest.py --split full --offline
python scripts\run_ablation.py --offline
python scripts\run_cost_sensitivity.py
```

The immutable original failing baseline remains under:

```text
outputs\baseline_raw\
```

## 7. Paper Trading

Open **Paper Trading** to view:

- Current paper equity and cash
- Realised P&L
- Unrealised P&L
- Open position
- Decision history
- Closed simulated trades
- Decision-to-next-session outcomes
- Paper equity history

Click **Record decision / advance paper ledger** to initialize or advance the
paper state.

Execution rules:

- A close-`t` BUY or SELL becomes pending.
- A pending signal can fill only on the next session's open.
- Existing commission, STT, slippage, sizing, stop, target, and loss-limit rules
  are reused.
- A repeated refresh for the same instrument and session is ignored.
- The ledger never connects to a broker.

Paper files are stored separately in:

```text
outputs\paper\decision_history.jsonl
outputs\paper\portfolio_state.json
outputs\paper\paper_trades.csv
outputs\paper\paper_equity.csv
outputs\paper\decision_outcomes.csv
```

## 8. Risk Monitor

Open **Risk Monitor** to inspect:

- Overall system health
- Data availability and freshness
- OHLC validation
- Factor calculation status
- Decision validity
- Paper-ledger integrity
- Paper exposure
- Stop-loss and target values
- Circuit-breaker and overall-loss status
- Known data-quality warnings

Status meanings:

- **HEALTHY**: checks passed
- **WARNING**: system works but requires attention, such as stale cached data
- **ERROR**: a required condition failed; do not treat the result as trustworthy

The monitor is deterministic and does not require Groq.

## 9. AI Evaluator

Open **AI Evaluator** to ask questions such as:

- Is the application functioning correctly?
- Is the latest data fresh?
- Why was BUY, SELL, or STAY OUT generated?
- Which factor contributed most?
- Why is the strategy underperforming?
- Is the strategy beating NIFTYBEES or NIFTY 50?
- Which ablation result is weakest?
- Are costs affecting returns?
- What experiment should be investigated next?

The evaluator receives structured:

- data and freshness status;
- factor scores;
- latest decision;
- health checks;
- paper-trading summary;
- historical scorecard;
- ablation and cost-sensitivity reports.

It cannot:

- change factor weights or thresholds;
- alter market data;
- modify risk rules;
- place orders;
- execute paper trades;
- claim profitability without measured evidence.

If Groq is unavailable, the application displays a deterministic measured
summary rather than inventing an AI explanation.

## 10. Run Tests

Run the full suite:

```powershell
python -m unittest discover -s tests -v
```

The tests cover:

- zero-lookahead factor behavior;
- next-open execution;
- costs and position sizing;
- duplicate decision prevention;
- paper P&L;
- stale and missing data;
- provider failure fallback;
- health checks;
- AI fallback and read-only context;
- valid decision labels.

## 11. Common Issues

### The page says data is stale

This means Yahoo did not refresh successfully or the latest cached completed
session is too old. Historical and paper results remain visible, but the source
must be treated as cached.

### Groq is not configured

Set `GROQ_API_KEY` in the same terminal before starting Streamlit. If it is not
set, use the deterministic evaluator response.

### `streamlit` is not recognized

Activate the virtual environment and install requirements:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run scripts\streamlit_app.py
```

### Port 8501 is already in use

Run on another port:

```powershell
python -m streamlit run scripts\streamlit_app.py --server.port 8502
```

Then open `http://localhost:8502`.

## 12. Safety and Scope

- Historical research and paper trading only
- No broker connection
- No real-money execution
- No intraday quote claims
- No fabricated market data
- No silent overwriting of raw or baseline backtest results
- All strategy changes require human review and rerunning the validation suite

The application's main purpose is to make the existing decision system
inspectable, reproducible, and explainable—not to promise returns.

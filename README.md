# QuantPulse — Explainable Five-Factor Trading Research Platform

[Open Live Demo](https://quantpulse-ua2ypbhndfb2rffcxry2j2.streamlit.app/)

> **Research and paper-trading software only. Not financial advice, a broker
> integration, or a profitable-trading guarantee.**

QuantPulse analyses `NIFTYBEES.NS` with five deterministic market-behaviour
factors and generates `BUY`, `SELL`, or `STAY OUT`. It combines market-data
validation, fixed rule-based scoring, long-only risk management, historical
backtesting, benchmark comparison, paper trading, diagnostic research insights,
and optional AI explanations.

The project deliberately preserves negative evidence. In the verified current
report, the strategy loses 15.14% while NIFTYBEES buy-and-hold gains 168.09%.
The application explains that result instead of presenting it as a success.

## 1. What This Project Does

- Downloads adjusted daily NSE ETF and benchmark data through `yfinance`.
- Validates and caches OHLCV data.
- Calculates five causal factors without future observations.
- Combines fixed weights into a composite signal.
- Simulates close-`t` signals filled at open `t+1`.
- Applies slippage, commission/STT, sizing, stops, targets, and loss controls.
- Compares strategy outcomes with same-window NIFTYBEES and NIFTY 50.
- Runs factor ablation and transaction-cost sensitivity.
- Maintains a separate paper-trading ledger.
- Displays deterministic explanations, research findings, and optional Groq
  interpretations in a six-page Streamlit interface.

## 2. How the Idea Evolved

### 2.1 Starting point: CANSLIM

The initial idea was inspired by CANSLIM principles:

- strong market direction;
- leading assets;
- momentum;
- institutional participation;
- relative strength;
- avoiding weak market conditions.

CANSLIM provided a useful decision framework, but a literal implementation was
not suitable for the selected product.

### 2.2 Product constraint changed the design

The selected instrument became `NIFTYBEES.NS`, a NIFTY 50 ETF.

An ETF has no single company's quarterly earnings, new-product criterion,
management team, or institutional ownership profile. Treating those fields as
if the ETF were one company would be misleading.

### 2.3 Translating principles into observable factors

| CANSLIM-inspired principle | Implemented interpretation |
|---|---|
| Current earnings / market strength | Trend Persistence |
| General market direction | Market Regime |
| Risk during weak markets | Inverse Volatility |
| Institutional sponsorship / demand | Volume Accumulation |
| Unusual market behaviour | Overnight-to-Intraday Drift |
| Leadership and timing | Composite score and entry gating |

This is **not** a literal CANSLIM or fundamental-analysis implementation. It is
a rule-based interpretation of selected market-related principles using data
that is observable for an ETF.

### 2.4 Why five factors?

The hackathon required five factors, an explainable decision, risk limits, and a
backtest. The factors cover five different dimensions:

1. Direction
2. Market environment
3. Risk state
4. Market participation
5. Trading-session behaviour

Overnight-to-Intraday Drift is the unusual additional factor.

### 2.5 Why fundamental analysis was not retained

- Fundamental data was not reliably aligned with an ETF.
- Daily trading signals and quarterly financial data operate at different
  frequencies.
- Data availability and corporate-action adjustment would add complexity.
- Incorrect timestamps could introduce look-ahead bias.
- The initial 24-hour constraint favored a small reproducible system.
- An incomplete fundamental/technical hybrid would be less testable than a
  focused market-data model.

### 2.6 Why risk and backtesting became central

The project evolved from a signal generator into a research platform by adding:

- next-day-open execution;
- costs and slippage;
- risk-based position sizing;
- stops, targets, and loss limits;
- chronological evaluation;
- benchmark and ablation analysis;
- paper-trading monitoring;
- source-data and health checks.

A BUY label alone is not evidence of a good strategy.

### 2.7 What the results changed

The initial report exposed a temporary 10× Yahoo Finance discontinuity on
2019-12-19 through 2019-12-20. That issue and a permanent breaker explained the
original five-trade failure.

The documented processed-data correction removed that source anomaly, but it
did not make the strategy profitable. The corrected replay still underperforms
buy-and-hold, so the project objective became:

> explain decisions, preserve failures, and diagnose why a strategy does not
> work—not hide negative results.

### 2.8 Final philosophy

> The project began with CANSLIM's idea of combining market leadership, trend,
> participation, and risk awareness. Because the final product is an ETF and
> fundamental data was not available in a reliable daily form, those principles
> were translated into five observable market-data factors. The resulting
> system is not a CANSLIM implementation and does not claim fundamental alpha.
> It is an explainable quantitative research platform designed to test,
> diagnose, and paper-monitor a rule-based strategy.

```text
CANSLIM-inspired principles
↓
ETF-compatible market-data interpretation
↓
Five deterministic factors
↓
Risk-aware backtesting
↓
Failure and data-quality diagnosis
↓
Paper trading and monitoring
↓
Explainable research and learning platform
```

## 3. System Architecture

```mermaid
flowchart TD
    A[Yahoo Finance via yfinance] --> B[src/data_loader.py]
    C[Raw or processed CSV / Parquet cache] --> B
    B --> D[Validation and explicit adjustments]
    D --> E[src/factors.py]
    E --> F[src/decision_engine.py]
    F --> G[src/risk_manager.py]
    G --> H[src/backtester.py]
    H --> I[outputs: metrics, trades, equity, ablation]
    D --> J[src/monitoring.py]
    E --> J
    F --> J
    J --> K[src/paper_trading.py]
    J --> L[src/system_health.py]
    I --> M[src/research_insights.py]
    K --> M
    M --> N[Streamlit presentation layer]
    I --> N
    L --> N
    I --> O[src/ai_evaluator.py]
    L --> O
    K --> O
    O --> N
```

Important boundaries:

- `outputs/` contains reproducible historical reports.
- `outputs/baseline_raw/` preserves the original failing backtest.
- `outputs/paper/` is runtime paper state and is not permanent on Streamlit
  Cloud.
- `src/research_insights.py` performs deterministic diagnostics.
- `src/ai_evaluator.py` is read-only and optional.

## 4. The Five Factors

The weights sum to one: `0.30 + 0.25 + 0.15 + 0.15 + 0.15`.

### 4.1 Trend Persistence — 30%

Let `C_t` be adjusted close.

```text
short momentum = C_(t-5) / C_(t-68) - 1
long momentum  = C_(t-5) / C_(t-131) - 1
momentum       = 0.60 × short + 0.40 × long
```

The momentum value is ranked as a percentile inside a rolling 252-session
history.

- Higher score: momentum is higher relative to its recent historical values.
- Lower score: momentum is lower relative to recent history.
- Limitation: a percentile is not a probability of profit and can peak before a
  reversal.

### 4.2 Market Regime — 25%

Two binary checks are calculated:

```text
trend condition = NIFTY 50 close > SMA_100
volatility condition = 20-day realized volatility <= rolling 75th percentile
regime = (trend condition + volatility condition) / 2
```

Possible scores are `0`, `0.5`, and `1`.

- `0`: neither condition is favorable and the entry gate closes.
- `0.5`: one condition is favorable.
- `1`: both are favorable.

The factor is discrete, not probabilistic.

### 4.3 Inverse Volatility — 15%

```text
volatility = standard deviation of 20 daily returns × sqrt(252)
score      = 1 - rolling 252-session percentile rank(volatility)
```

A higher score means recent volatility is lower relative to history. It does
not predict direction; a quiet period can precede either a trend or a break.

### 4.4 Volume-Confirmed Accumulation — 15%

```text
accumulation = ln((20-day up-volume sum + 1)
                  / (20-day down-volume sum + 1))
```

The raw value is mapped using rolling 5th and 95th percentile bounds over 252
sessions and clipped to `[0, 1]`.

A higher score means stronger recent up-day volume relative to down-day volume.
ETF volume can include market-making and flow activity, so it does not guarantee
price appreciation.

### 4.5 Overnight-to-Intraday Drift — 15%

```text
overnight = ln(Open / previous Close)
intraday  = ln(Close / Open)
drift     = rolling 20-day sum(overnight - intraday)
```

The raw drift is mapped with the same rolling 5th/95th-percentile method and
clipped to `[0, 1]`.

A higher score means overnight return has been stronger relative to intraday
return. Daily OHLC data cannot explain the exact intraday cause.

## 5. Decision Engine

The weighted composite is:

```text
score = 0.30 × trend
      + 0.25 × regime
      + 0.15 × inverse volatility
      + 0.15 × volume
      + 0.15 × overnight drift
```

Rules:

- `BUY`: composite score at or above `0.58`, provided the regime gate is open.
- `SELL`: composite score at or below `0.42`.
- `STAY OUT`: score is between thresholds, regime is zero, or required factor
  history is unavailable.

The score is a normalized rule input. It is **not a probability of profit**.

## 6. Execution and Risk

- Long-only
- Signal at close `t`
- Simulated fill at open `t+1`
- Commission: 10 bps
- STT: 0.1 bps
- Slippage: 5 bps
- Maximum risk per trade: 1% of equity
- Stop loss: 4%
- Profit target: 8%
- Maximum drawdown breaker: 15% with a 21-session cooldown
- Overall loss stop: 15% of initial capital

Position size is the minimum quantity allowed by cash, maximum allocation, and
the configured risk budget. When a daily bar could hit both stop and target, the
backtest assumes the conservative stop-first outcome.

## 7. Verified Historical Results

These are read from the current generated report:

| Metric | Strategy | NIFTYBEES buy-and-hold | NIFTY 50 buy-and-hold |
|---|---:|---:|---:|
| Total return | -15.14% | 168.09% | 141.73% |
| CAGR | -1.81% | 11.61% | 10.33% |
| Sharpe | -0.25 | 0.82 | 0.68 |
| Maximum drawdown | 38.60% | 36.34% | 38.44% |
| Completed trades | 148 | — | — |
| Win rate | 29.05% | — | — |
| Profit factor | 0.88 | — | — |
| Time in market | 36.38% | 100% | 100% |

The corrected strategy still underperforms both buy-and-hold benchmarks.

Additional measured diagnostics:

- total trade costs: approximately ₹7,960;
- NIFTYBEES return while the strategy held no position: 71.10%;
- 30.41% of completed entries had a negative 20-session market outcome;
- 19 losing trades occurred while NIFTYBEES rose over the entry-to-exit window;
- stop-loss exits produced the largest aggregate loss;
- all validation ablation scenarios remained negative;
- validation cost sensitivity remained negative at 5, 10, 20, and 50 bps
  round-trip cost assumptions.

These findings are diagnostic evidence, not proof that a particular parameter
change will improve future performance.

## 8. Learning from Mistakes

The Backtest Lab separates:

1. **Measured observation** — what the existing replay reports.
2. **Evidence** — the trades, metrics, regime, or ablation supporting it.
3. **Possible explanation** — an explicitly labelled hypothesis.
4. **Suggested investigation** — a controlled experiment.
5. **Validation rule** — how to test it without look-ahead or leakage.

The application does not automatically learn or modify strategy parameters.
Possible future experiments include factor removal, gate-only comparisons,
unchanged-entry exit alternatives, cost attribution, and walk-forward
validation.

Any strategy change must be selected on development data and tested on a locked
unseen period.

## 9. Dashboard Guide

### Overview

Shows the latest completed date, signal, composite score, paper account, data
freshness, system health, recent market chart, and benchmark summary. A BUY here
is a rule output—not evidence of future profit.

### Factor Intelligence

Shows formula-derived factor meanings, current scores, weights, composite
contributions, observed factor association, correlations, and ablation.

### Backtest Lab

Explains historical strategy performance, benchmark opportunity cost, costs,
exit attribution, regime attribution, and Learning from Mistakes.

### Paper Trading

Records new close-time decisions and simulates their next-open fills. It displays
cash, open positions, realised/unrealised P&L, outcomes, and decisions. It never
places real orders.

### Risk Monitor

Runs deterministic checks for data freshness, OHLC integrity, factors,
decision labels, paper-ledger integrity, and risk-limit state.

### AI Evaluator

Starts with a deterministic research brief. Optional Groq chat explains that
measured context but cannot alter data, rules, risk controls, or execution.

## 10. Technology Stack

- **Language:** Python 3.11+
- **Data processing:** pandas, NumPy
- **Market data:** yfinance / Yahoo Finance
- **Caching:** CSV first; optional Parquet when `pyarrow` is installed separately
- **Configuration:** YAML
- **Visualization:** Matplotlib and Plotly
- **Application:** Streamlit
- **Optional AI:** Groq through its HTTP API
- **Testing:** Python `unittest`
- **Storage:** repository CSV/JSON/Parquet files and ephemeral paper state

## 11. Installation

### Windows PowerShell with `uv`

```powershell
git clone https://github.com/sutharimanikanta/QuantPulse.git
cd QuantPulse
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
copy .env.example .env
python -m streamlit run scripts\streamlit_app.py
```

Open `http://localhost:8501`.

`pyarrow` is not a direct application requirement. The deployment requirements
intentionally install no standalone Parquet build dependency; Streamlit may
install a compatible `pyarrow` wheel as one of its own dependencies, while the
application cache remains functional with CSV alone. Local users who want
Parquet acceleration can install a Python-compatible wheel explicitly:

```bash
python -m pip install "pyarrow>=15,<20"
```

If `uv` is not installed:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### macOS/Linux

```bash
git clone https://github.com/sutharimanikanta/QuantPulse.git
cd QuantPulse
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
python -m streamlit run scripts/streamlit_app.py
```

### Optional local Groq configuration

Edit `.env`:

```env
GROQ_API_KEY=
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_DISABLED=false
```

Keep real values only in local `.env` or the hosting platform's secret store.

### Tests and reports

```bash
python -m unittest discover -s tests -v
python scripts/run_backtest.py --split full --offline
python scripts/run_ablation.py --offline
python scripts/run_cost_sensitivity.py
python scripts/refresh_paper.py --offline
```

## 12. Streamlit Community Cloud

1. Push the repository to GitHub.
2. Open [Streamlit Community Cloud](https://streamlit.io/cloud).
3. Choose **Create app** and connect the GitHub repository.
4. Select branch `main`.
5. Set the entry point to:

```text
scripts/streamlit_app.py
```

6. Open the app's **Settings → Secrets** and optionally add:

```toml
GROQ_API_KEY = "your-new-key"
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_DISABLED = "false"
```

7. Deploy the app.
8. Verify:
   - all six pages render;
   - the Overview shows cache/source freshness;
   - Backtest Lab shows the negative benchmark gap;
   - Paper Trading clearly labels ephemeral storage;
   - the deterministic AI brief works without Groq.
9. Copy the generated Streamlit URL.
10. Replace this placeholder:

```md
[Open Live Demo](ADD_STREAMLIT_CLOUD_URL_HERE)
```

The repository includes `.streamlit/config.toml` and
`.streamlit/secrets.toml.example`.

### Cloud persistence limitation

Streamlit Community Cloud does not guarantee that local files survive a restart,
redeploy, sleep/wake cycle, or infrastructure replacement. Therefore:

- checked-in historical reports are reproducible examples;
- new paper decisions and trades are session/instance-local on Cloud;
- a Cloud restart can reset the paper ledger.

Do not treat the Cloud paper ledger as durable account history. Persistent
multi-user storage would require an external database or object store and is
intentionally outside this dependency-light project.

## 13. Repository Contents

```text
.
├── .streamlit/
├── config/
├── data/
├── docs/
├── outputs/
│   └── baseline_raw/
├── scripts/
├── src/
├── tests/
├── application_user_guide.md
├── README.md
└── requirements.txt
```

Files that must remain private:

- `.env`
- `.streamlit/secrets.toml`
- any real Groq key
- credentials from a future deployment or broker integration

They are ignored and are not required to run deterministic research pages.

## 14. Limitations and Responsible Use

- Historical performance does not guarantee future performance.
- The verified strategy underperforms its benchmark in the tested period.
- Daily OHLC cannot prove exact intrabar stop/target ordering.
- Yahoo Finance may contain missing, adjusted, or discontinuous observations.
- The known 2019 adjustment is documented; raw data is preserved.
- Paper fills are not real order fills and omit broker/order-book realities.
- Cloud paper state is ephemeral.
- AI output can be wrong and remains subordinate to measured evidence.
- There is no broker integration and no real order placement.
- The application is not financial advice.

## 15. Realistic Future Research

- Walk-forward and alternative chronological evaluation.
- Statistical significance and bootstrap checks.
- More robust corporate-action validation.
- Explicit MAE/MFE and path-dependent exit analysis.
- Improved transaction-cost and spread models.
- Alternative ETF and benchmark studies.
- Durable external storage for paper decisions.
- Independent model review before considering any parameter change.

See [application_user_guide.md](application_user_guide.md) for a practical
beginner walkthrough.

## Technical Project Knowledge

### Q1. Architecture & Workflow

The primary Streamlit entry point is `scripts/streamlit_app.py`. The
application loads validated market data, computes five causal factors, applies
a fixed decision engine, and routes results to overview, factor, backtest,
paper-trading, risk and AI evaluation pages.

The core data flow starts in `src/data_loader.py`, which downloads or caches
Yahoo Finance/yfinance data and validates OHLC fields. `src/factors.py`
constructs leak-free factor values using current and earlier observations.
`src/decision_engine.py` combines the factors with fixed weights and emits BUY,
SELL or STAY OUT with an explanation. `src/risk_manager.py` calculates position
size and execution costs, while `src/backtester.py` executes chronological,
long-only, next-open simulations.

`src/paper_trading.py` maintains runtime paper decisions and fills.
`src/monitoring.py` and `src/system_health.py` check data, ledger and risk
state. `src/research_insights.py` performs deterministic diagnostics, and
`src/ai_evaluator.py` adds optional Groq-based explanation without changing
the data or strategy rules.

### Q2. Technical Decisions

The project uses pandas and NumPy for deterministic historical calculations
and yfinance for market data. Streamlit provides a Python-only dashboard with
six research pages. Matplotlib and Plotly support charting, and CSV is the
primary cache format. Parquet is optional because the application can operate
without pyarrow.

The NIFTYBEES strategy uses five normalized factors instead of literal
fundamental CANSLIM criteria because an ETF has no quarterly earnings or
management measures equivalent to a stock. Fixed weights and thresholds were
selected as a transparent research system, not an adaptive ML model. The
application deliberately exposes the strategy's negative historical result
rather than optimizing for an impressive demo.

Backtests execute close-time signals at the next open, which is an explicit
anti-look-ahead convention for the available daily OHLC data. Conservative
stop-first ordering is used when an intraday bar could reach both stop and
target, acknowledging the limitation of daily OHLC granularity.

Groq is optional. `ai_evaluator.py` is read-only and can explain deterministic
results; it cannot update parameters, risk controls or paper orders.

### Q3. Core Implementation & Engineering

`compute_factors()` in `src/factors.py` implements:

- Trend persistence from shifted short and long momentum percentiles.
- Market regime from benchmark trend and volatility conditions.
- Inverse volatility from rolling annualized asset volatility rank.
- Volume accumulation from 20-day up/down volume ratios.
- Overnight-to-intraday drift from close/open and open/previous-close returns.

`_percentile_rank()` and `_bounded_map()` normalize values using rolling history.
`assert_no_lookahead()` checks whether changing future rows changes earlier
factor values.

`DecisionEngine.generate()` calculates weighted contributions and applies the
buy/sell thresholds and market-regime gate. `RiskManager.size_position()` limits
quantity using risk budget, maximum allocation and available cash.
`Backtester.run()` maintains cash and positions, applies commission, STT,
slippage, stops, targets and drawdown breakers, and records trades and equity
rows.

`paper_trading.py` mirrors the next-open paper execution concept and separates
paper state from the historical backtest. `reporting.py` aggregates metrics,
benchmark comparisons and research outputs.

### Q4. Challenges & Debugging

A source-visible Yahoo Finance discontinuity was handled by preserving raw data
and documenting a 2019 adjusted-data anomaly. The README records that the
initial failure and permanent breaker analysis required correction; final
corrected replay still underperformed the benchmark.

The project uses chronological splits and negative-evidence outputs to reduce
the risk of accidentally presenting an overfit or successful-looking backtest.
The factor code uses shifted momentum and rolling mapping to reduce look-ahead.
Daily bars still cannot prove exact intrabar stop/target order.

Source-visible limitations include:

- yfinance availability and adjusted-data quality are external dependencies.
- The strategy is long-only and does not account for spread, market depth or
  real broker constraints.
- Paper fills are simulated, not real order fills.
- Cloud paper state is documented as ephemeral.
- The documented historical metrics are checked-in reports, not a guarantee of
  future performance.

### Q5. Evaluation & Improvements

The repository includes eight test modules covering core factors, paper trading,
monitoring, AI fallback, runtime config, cloud compatibility, system health and
research diagnostics. Tests use Python `unittest`.

Verified in the README are negative historical strategy results:

- Strategy return: -15.14%
- NIFTYBEES buy-and-hold return: 168.09%
- NIFTY 50 buy-and-hold return: 141.73%
- 148 completed trades
- 29.05% win rate
- 0.88 profit factor

These metrics are historical report evidence. They were not re-executed in this
README update. The repository also reports cost sensitivity and ablation checks,
but no statistical bootstrap or walk-forward result was verified.

Potential improvements include:

- Walk-forward validation and bootstrap significance tests.
- Explicit MAE/MFE and path-dependent exit analysis.
- More robust corporate-action and discontinuity validation.
- Alternative ETF and benchmark studies.
- Durable external storage for paper decisions.
- Independent parameter review before any live-risk change.
- More explicit out-of-sample evaluation datasets and repeatable CI execution.

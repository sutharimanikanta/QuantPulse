# Dumroo 5-Factor Trading Decision System — One-Page Design

## System

**Product:** NIFTYBEES.NS, daily data, against ^NSEI. **Decision:** close-`t`
signal, open-`t+1` fill. **Long-only states:** BUY, SELL, STAY OUT.

The composite uses trend persistence (30%), market regime (25%), inverse
volatility (15%), volume-confirmed accumulation (15%), and overnight-to-intraday
drift (15%). Every decision records a score and the dominant positive/negative
factor contribution. The overnight/intraday decomposition is the unusual bonus
factor: it tests whether opening-session information or intraday movement is
carrying the ETF.

## Risk and execution

- 1% nominal maximum risk per trade
- 4% stop, 8% profit target
- 15% circuit-breaker drawdown and 15% overall capital loss stop
- whole-share sizing limited by risk, cash, and 100% allocation
- commission/STT plus adverse slippage on every entry and exit
- conservative stop-before-target assumption when one daily bar can span both
- 1% monthly research target; target misses are reported, not concealed

## Evidence

The originally downloaded cache exposed a temporary 10× quote discontinuity on
19–20 Dec 2019. The immutable raw baseline is preserved at
`outputs/baseline_raw/`. It produced -23.40%, -0.34 Sharpe, 24.29% drawdown, and
five trades because the event triggered a permanent breaker.

An explicitly documented processed-data adjustment resolves the two temporary
quotes. The corrected replay is deliberately **not presented as a winning
strategy**: it has 148 completed trades, -15.14% return, -0.25 Sharpe, and reaches
the overall loss stop. Same-window NIFTYBEES and NIFTY 50 buy-and-hold evidence is
substantially stronger. Validation leave-one-factor-out scenarios remain negative;
removing the market-regime weight/gate is controlled separately.

This is the key limit: the strategy thesis and execution controls are
reproducible, but the factor composite has not demonstrated competitive
out-of-sample alpha. No positive claim is inferred from the original five trades.

## What was left out and why

No ML, LLM signal, deep learning, intraday feed, options, or multi-stock basket:
they would enlarge the search space and make a weak daily thesis harder to
falsify. No RSI/MACD/candlestick-pattern classifier was added because decoration
is not evidence. A compact Streamlit page provides factor contribution, entry/exit
markers, benchmark curves, trade audit, and deterministic offline replay.

## AI log

AI was used to scaffold modules, inspect factor leakage, calculate diagnostics,
draft tests/docs, and build the demo. AI initially treated a Yahoo Finance quote
anomaly as ordinary market behavior and did not compare a permanent breaker with
post-breaker opportunity cost. It was also too optimistic about the five-trade
result. The corrections were human-reviewed: immutable raw baseline, explicit
source adjustment, OHLC continuity checks, controlled ablation, benchmark/cash
comparisons, cost sensitivity, and honest negative evidence.

## Reproduce

```bash
python -m unittest discover -s tests -v
python scripts/run_backtest.py --split full --offline
python scripts/run_ablation.py --offline
python scripts/run_cost_sensitivity.py
streamlit run scripts/streamlit_app.py
```

Historical research only; no real-money execution.


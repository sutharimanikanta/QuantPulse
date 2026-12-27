# Dumroo Hackathon 2026 — Revised Competition Plan

**Deadline:** 28 December 2026, 7:00 PM IST  
**Submission:** deterministic five-factor, long-only NSE decision system  
**Primary objective:** produce a defensible, explainable strategy with reproducible
out-of-sample evidence and a reliable demo—not a visually elaborate strategy.

## 1. Honest Baseline Assessment

The engineering skeleton is useful, but the current baseline is **not competition-ready**:

| Evidence from current full run | Result | Assessment |
|---|---:|---|
| Total return | -23.40% | Not competitive |
| Sharpe ratio | -0.34 | Poor risk-adjusted evidence |
| Maximum drawdown | 24.29% | Circuit breaker failed its intended 15% protection |
| Win rate | 20% | Weak |
| Profit factor | 0.07 | Grossly unattractive payoff |
| Completed trades | 5 over about 9 years | Too few observations for statistical confidence |
| Validation baseline | -6.37%, Sharpe -1.22 | Not an acceptable model |
| Leave-one-factor-out | Every variant loses money | Fixed score/weights are not yet justified |

The main problem is not missing polish. The strategy logic, baseline metrics, and
risk accounting need diagnosis before the locked test is defensible.

### Critical weaknesses

1. **No benchmark evidence.** Strategy return is not compared with buy-and-hold
   NIFTY 50 or NIFTYBEES on the same dates, fees, and cash exposure.
2. **Circuit-breaker behavior is suspicious.** A 24% drawdown despite a configured
   15% threshold indicates that a close-based breaker schedules an exit too
   late or is disabled after an opening loss. Add unit tests around breaching,
   gap risk, queued sells, and peak-equity resets.
3. **Too few completed trades.** A few discretionary-looking threshold trades
   cannot support claims of win rate or edge. Diagnose whipsaw versus excessive
   strictness and report exposure/time in market.
4. **Signal-to-position interaction is unverified.** The initial `BUY` has a
   one-day delay as intended, but exits and same-day stop/target ordering require
   explicit tests. Intraday stop versus target ambiguity must use a documented,
   conservative convention.
5. **Full-history metrics mix development and test.** The headline result should
   separate train, validation, and untouched locked test.
6. **The current test has already been observed.** Do not use the existing test
   result to tune parameters. From now on, either lock the exact current rules or
   select a revised untouched future/holdout segment and declare the protocol.
7. **Factor ablation contradicts the chosen weights.** Several exclusions improve
   validation performance. Reduce or redesign weak factors only on validation,
   then freeze and test once.
8. **Raw-data immutability needs verification.** Do not silently substitute
   synthetic data in a real-evidence report. Clearly label every source and
   checksum cached input files.
9. **Documentation lacks a scorecard.** Judges need a one-page table for strategy,
   benchmark, walk-forward robustness, drawdown, costs, exposure, and ablation.
10. **Potentially misleading risk definitions.** Net return, CAGR, monthly profit,
    Sharpe, profit factor, and annualization denominators must be unit-tested and
    defined in the report.

## 2. What Not to Build

Do not spend the remaining time on:

- candlestick-pattern classifiers;
- decorative indicators such as RSI, MACD, Bollinger Bands, or Fibonacci overlays
  without out-of-sample evidence;
- multiple stocks/baskets before one ticker has a credible process;
- ML, LLM-generated signals, or complex optimization;
- a large Streamlit app with many tabs and configuration knobs;
- intraday claims based on daily OHLC data;
- animated charts or screenshot-heavy presentation;
- synthetic data except as a clearly labelled software smoke test;
- unrestricted parameter sliders that let the user curve-fit the demo.

These features would add surface area, bugs, and selection bias without improving
strategy quality.

## 3. Revised Priorities: Impact vs Time

| Priority | Deliverable | Impact | Time | Gate |
|---|---|---:|---:|---|
| P0 | Benchmark, correct breaker, execution tests | Very high | 2.5 h | No metric ambiguity; circuit breaker demonstrably enforced |
| P0 | Validation-only diagnosis and factor cleanup | Very high | 2.0 h | Baseline stops losing solely because of obvious factor/threshold defects |
| P0 | Walk-forward robustness and cost sensitivity | Very high | 2.5 h | Results reported across folds and realistic cost scenarios |
| P1 | Locked test and honest scorecard | Very high | 1.5 h | Test run once after rule freeze; no further tuning |
| P1 | Compact interactive Streamlit demo | High | 2.0 h | Offline default; regenerates from deterministic cached evidence |
| P1 | One-page design/proposal PDF and demo script | High | 2.0 h | Explains thesis, evidence, limitations, and controls in under 3 minutes |
| P2 | Robustness labels and failure/fallback panel | Medium | 1.0 h | Shows data source, cache age, split status, and assumptions |
| P2 | Optional second liquid ETF/universe extension | Low now | 2.0 h | Only if all P0/P1 work passes |

**Stop-work rule:** if evidence remains weak, submit the strongest explainable
risk-controlled result and disclose it honestly. Do not optimize until the test
looks positive.

## 4. Strategy and Backtest Hardening

### 4.1 Metrics that are mandatory

Compute the same metric set for strategy and benchmark:

- total return and CAGR;
- annualized Sharpe, Sortino, and volatility;
- maximum drawdown and recovery duration;
- Calmar ratio;
- win rate, average win/loss, payoff ratio, and profit factor;
- number of trades, turnover, and average holding period;
- time in market and cash exposure;
- worst month and positive-month percentage;
- annual and monthly returns;
- benchmark alpha and information ratio.

Add:

- NIFTY 50 buy-and-hold as the primary benchmark;
- NIFTYBEES buy-and-hold to isolate signal/risk-overlay value;
- a stay-in-cash baseline.

Benchmark metrics must use the same date range and transaction-cost assumptions.

### 4.2 Execution and risk tests

Add focused unit tests for:

- no factor value changes when only future OHLCV changes;
- close-at-`t` signal cannot affect open fill at `t`;
- next-open fill and adverse slippage on every entry/exit;
- stop and target in the same candle;
- stop/target gaps beyond the opening price;
- risk sizing never exceeds configured cash or risk;
- 15% drawdown triggers exit/new-entry block immediately under the chosen
  end-of-bar policy;
- equal-priced/no-volume days;
- splits, factor warm-up, and missing/duplicate dates;
- valid BUY/SELL/STAY OUT labels and non-empty output.

Use a conservative documented OHLC-bar assumption: if both stop and target can be
hit within one bar, assume the stop occurs first unless a reliable intraday source
is available.

Add cost stress cases at 5, 10, 20, and 50 basis points of total round-trip cost.
Costs should appear in the scorecard rather than being tuned away.

### 4.3 Factor diagnosis

Using **train + validation only**, report:

- standalone factor information/return deciles;
- factor turnover and correlation matrix;
- factor contribution to BUY days and completed trades;
- leave-one-factor-out results;
- weight sensitivity around the fixed default;
- how many trades are caused by each threshold/exit condition.

Candidate rule changes are limited and economically motivated:

- lower the sell threshold effect or use SELL as an exit without increasing
  exposure;
- replace a persistently weak factor rather than retaining it because it is
  visually interesting;
- simplify the regime factor to an explicit binary/trend gate if the blended
  0/0.5/1 mapping is not additive;
- use volatility to scale exposure rather than duplicating it as both factor and
  rank;
- cap turnover and require a minimum holding period if costs dominate;
- retest whether the configured fixed stops destroy positive trend expectancy.

Do not optimize dozens of combinations. Candidate count should be small,
recorded, and chosen for stability rather than the best single fold.

## 5. Validation Protocol

Use historical data of at least the last several years, with a minimum of two
years in the final evaluation window.

1. Define development folds and a final locked period **before any further
   experimentation**.
2. Run expanding or rolling walk-forward folds on development data only.
3. Select one simple candidate using validation Sharpe, drawdown, factor
   consistency, costs, and trade sufficiency—not only return.
4. Freeze config, record a hash/checksum, and make no subsequent rule edits.
5. Run the locked period once.
6. Publish all folds, including poor folds; do not report only the best one.
7. A strategy may be considered competitive only if it has:
   - positive validation/locked risk-adjusted return or a clear lower-drawdown
     advantage versus benchmark;
   - at least roughly 20 independently reasoned trades across development;
   - stable performance when one factor or small parameter changes;
   - no indication that results depend on one lucky trade/year;
   - drawdown behavior consistent with the risk specification.

If it does not beat the benchmark, the honest differentiator becomes controlled
downside, explainability, and reproducibility. That must be stated—not hidden.

## 6. Interactive Demo Scope

Build one compact Streamlit page only after the P0 evidence gates pass.

### Required controls

- cached symbol selector: NIFTYBEES and the benchmark, with one optional stock;
- date-range or split selector;
- locked strategy preset plus a clearly labelled research/what-if mode;
- a small set of research controls: buy threshold, stop loss, and transaction cost;
- prominent “re-run is an experiment, not locked evidence” notice.

### Required panels

1. **Decision card:** latest BUY/SELL/STAY OUT, composite score, regime status,
   and plain-language reason.
2. **Factor contribution waterfall:** normalized positive/negative contribution
   for the five factors.
3. **Price chart:** close line, SMA(100), benchmark regime background, and actual
   entry/exit markers. Use candlesticks only if a lightweight library already
   exists and adds clarity; they are not a scoring requirement.
4. **Portfolio versus benchmark:** equity, drawdown, and monthly return visuals.
5. **Evidence table:** strategy, NIFTY 50, NIFTYBEES, and cash metrics.
6. **Trade log:** entry/exit, score, reason, costs, and realized P&L.
7. **Data/risk status:** cache timestamp, selected split, data source, cost model,
   circuit-breaker status, and locked-config hash.

Interactive charts are useful here for inspection, not as a substitute for
performance. Keep Matplotlib outputs as the deterministic fallback, and default
the dashboard to `--offline` so the demo cannot fail due to network access.

## 7. Genuine Differentiators

The highest-value differentiators are:

1. **Auditable reasoned decisions:** every BUY/SELL explains which factor
   contributors crossed the threshold.
2. **Benchmark-isolated value:** quantify whether the system adds value over
   NIFTYBEES itself, not merely whether the underlying market rose.
3. **Honest leakage controls:** future-mutation tests, causal normalization,
   immutable raw data, recorded split lock, and deterministic replay.
4. **Risk failure demonstration:** unit-tested gaps and breaker behavior, rather
   than a generic max-drawdown number.
5. **Cost and ablation transparency:** publish factor removals and cost sensitivity,
   including unattractive results.
6. **Judge-ready interactive replay:** one date can be replayed to show close-time
   factors, next-open fill, and realized outcome.

These differentiate the project more credibly than candlestick-pattern labels,
dozens of indicators, or a complex UI.

## 8. Submission and Demo

### Deliverables

- `README.md` with a three-minute quickstart and architecture;
- `docs/one_page_design.md` and a PDF export, within the submission portal's
  stated page/file limits;
- `docs/scorecard.md` with all strategy/benchmark/robustness metrics;
- `docs/reproducibility.md` with input checksums, config hash, Python version,
  dependency versions, split dates, and commands;
- `outputs/locked_test_metrics.json`, trades, equity, and charts;
- optional 60–90 second demo video, with no unverified claims;
- `streamlit run scripts/streamlit_app.py` dashboard;
- concise AI usage log if the hackathon asks for it, otherwise place in appendix.

The screenshot provided is only the portal's project-upload screen. The proposal
and resume are submissions metadata; neither should distract from the required
repository, evidence, or live demo.

### Three-minute demo

1. 20 sec — state the trading problem and deterministic five-factor thesis.
2. 30 sec — show one decision with factor contributions and next-open execution.
3. 45 sec — show locked benchmark scorecard, drawdown, and cost stress.
4. 30 sec — show factor ablation and one failed/weak component honestly.
5. 30 sec — demonstrate offline replay and a single research adjustment.
6. 25 sec — limitations, risk controls, and reproducible command.

### Judging optimization

- **Strategy quality:** economic hypothesis, stable factors, benchmark-relative
  and out-of-sample evidence.
- **Backtesting:** no-look-ahead proof, realistic fills/costs, multi-fold
  robustness, complete metric definitions.
- **Code quality:** tests, typed modular interfaces, config-driven rules,
  deterministic offline execution, clear failures.
- **Risk management:** conservative stop/target logic, risk-based sizing,
  unit-tested breaker, drawdown/recovery/cost reporting.
- **Demo:** fast offline start, one coherent story, visible evidence, and honest
  limitations rather than salesmanship.

## 9. Immediate Execution Order

1. Freeze a clean snapshot of the current cache/config and benchmark it.
2. Fix and test the circuit breaker/execution accounting.
3. Run factor/threshold/trade diagnostics on development folds only.
4. Pick at most one or two simplified candidate configurations.
5. Run validation and cost stress; select for stability.
6. Lock config and run final period once.
7. Generate deterministic reports and scorecard.
8. Build the single-page Streamlit demo from those reports.
9. Prepare the proposal PDF, three-minute script, and clean-install test.
10. Preserve all fallback artifacts and perform one fully offline rehearsal.

## 10. Success Definition

A top-tier submission is not one that claims the highest in-sample return. It is
one that demonstrates:

- reproducible data and decisions;
- a plausible economic thesis;
- credible validation and a genuinely locked test;
- benchmark-relative and downside evidence;
- understandable reasons for both wins and losses;
- disciplined risk controls;
- a polished but small demo that survives network failure.

The strategy's limitations must be visible. Credible negative evidence plus a
strong research process is stronger than an attractive dashboard built on an
unvalidated backtest.

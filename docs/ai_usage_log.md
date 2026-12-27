# AI Usage Log

## Used for

- Initial Python module scaffolding and configuration
- Causal factor/code review
- Diagnostic scripts for trades, factors, data discontinuities, and costs
- Unit tests, Streamlit demo, and submission documentation

## Errors identified and rejected

- Treating the Dec 2019 10× price discontinuity as a normal market gap
- Interpreting only five post-breaker trades as strategy selectivity
- Combining factor-weight removal and regime-gate removal in one ablation
- Permanent breaker behavior producing an attractive but misleading locked cash
  result
- Presenting visualization before benchmark-relative evidence

## Changes made after review

- Preserved original output in `outputs/baseline_raw`
- Kept raw cache immutable and made processed adjustment explicit
- Added continuity/OHLC validation
- Added benchmark, cash, target, cost, and time-in-market reporting
- Added controlled regime-ablation scenarios
- Added next-open, no-lookahead, adjustment, sizing, and label tests
- Disclosed that the corrected strategy still underperforms

All generated code and metrics were reviewed and rerun locally. AI output was not
used to create trading recommendations or deploy real-money orders.


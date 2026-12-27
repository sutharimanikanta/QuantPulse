# Reproducibility Record

- Python: 3.11+ recommended
- Product: `NIFTYBEES.NS`
- Benchmark: `^NSEI`
- Start date: 2018-01-01
- Data: daily yfinance OHLCV, auto-adjusted
- Processed correction: 19–20 Dec 2019 multiplied by 10.0 because the rows form a
  temporary reciprocal 10× discontinuity
- Raw baseline: `outputs/baseline_raw`
- Splits: 60% train / 20% validation / 20% test
- Offline mode: enabled in the demo
- Test policy: existing test result must not be tuned; report it transparently
- Overall loss limit: 15% of initial capital
- Risk per trade: 1% nominal

The config hash is shown in the dashboard. Re-run the commands in
[README.md](../README.md) from a clean dependency environment. No command requires
network access when `--offline` is used and the checked-in/local cache exists.


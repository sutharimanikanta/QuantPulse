"""Leak-free construction of the five deterministic trading factors."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FACTOR_COLUMNS = [
    "trend_persistence",
    "market_regime",
    "inverse_volatility",
    "volume_accumulation",
    "overnight_drift",
]


def _percentile_rank(series: pd.Series, window: int) -> pd.Series:
    """Map each value against its own value-inclusive rolling history."""
    minimum = min(30, window)
    return series.rolling(window, min_periods=minimum).apply(
        lambda values: float(pd.Series(values).rank(pct=True).iloc[-1]),
        raw=True,
    )


def _bounded_map(series: pd.Series, window: int) -> pd.Series:
    """Map a signed factor monotonically into [0, 1] from causal history."""
    low = series.rolling(window, min_periods=min(30, window)).quantile(0.05)
    high = series.rolling(window, min_periods=min(30, window)).quantile(0.95)
    denominator = (high - low).replace(0.0, np.nan)
    return ((series - low) / denominator).clip(0.0, 1.0).fillna(0.5)


def compute_factors(
    asset: pd.DataFrame,
    benchmark: pd.DataFrame,
    factor_config: dict[str, Any],
) -> pd.DataFrame:
    """Compute factors available at each close using only current/past observations."""
    close = asset["Close"]
    benchmark_close = benchmark["Close"].reindex(asset.index)
    skip = int(factor_config.get("trend_skip_recent", 5))
    short = int(factor_config.get("trend_short", 63))
    long = int(factor_config.get("trend_long", 126))
    short_momentum = close.shift(skip) / close.shift(short + skip) - 1.0
    long_momentum = close.shift(skip) / close.shift(long + skip) - 1.0
    momentum = 0.6 * short_momentum + 0.4 * long_momentum
    trend = _percentile_rank(
        momentum, int(factor_config.get("trend_quantile_window", 252))
    )

    sma_window = int(factor_config.get("regime_sma", 100))
    vol_window = int(factor_config.get("volatility_window", 20))
    vol_rank_window = int(factor_config.get("volatility_quantile_window", 252))
    returns = benchmark_close.pct_change()
    realized_volatility = returns.rolling(vol_window, min_periods=vol_window).std()
    vol_limit = realized_volatility.rolling(
        vol_rank_window, min_periods=min(60, vol_rank_window)
    ).quantile(0.75)
    regime_above_sma = benchmark_close > benchmark_close.rolling(
        sma_window, min_periods=sma_window
    ).mean()
    regime_low_vol = realized_volatility <= vol_limit
    regime = (regime_above_sma.astype(float) + regime_low_vol.astype(float)) / 2.0

    asset_returns = close.pct_change()
    asset_volatility = asset_returns.rolling(
        vol_window, min_periods=vol_window
    ).std(ddof=0) * np.sqrt(252.0)
    inverse_volatility = 1.0 - _percentile_rank(
        asset_volatility, vol_rank_window
    )

    signed_volume = np.where(
        asset_returns > 0,
        asset["Volume"],
        np.where(asset_returns < 0, -asset["Volume"], 0.0),
    )
    up_volume = pd.Series(np.maximum(signed_volume, 0.0), index=asset.index)
    down_volume = pd.Series(np.maximum(-signed_volume, 0.0), index=asset.index)
    volume_window = int(factor_config.get("volume_window", 20))
    smooth = 1.0
    accumulation = np.log(
        (up_volume.rolling(volume_window, min_periods=volume_window).sum() + smooth)
        / (
            down_volume.rolling(volume_window, min_periods=volume_window).sum()
            + smooth
        )
    )
    volume_signal = _bounded_map(
        accumulation, int(factor_config.get("mapping_window", 252))
    )

    overnight = np.log(asset["Open"] / close.shift(1))
    intraday = np.log(close / asset["Open"])
    drift_window = int(factor_config.get("overnight_window", 20))
    drift = (overnight - intraday).rolling(drift_window, min_periods=drift_window).sum()
    overnight_signal = _bounded_map(
        drift, int(factor_config.get("mapping_window", 252))
    )

    factors = pd.DataFrame(
        {
            "trend_persistence": trend,
            "market_regime": regime,
            "inverse_volatility": inverse_volatility,
            "volume_accumulation": volume_signal,
            "overnight_drift": overnight_signal,
        },
        index=asset.index,
    )
    return factors[FACTOR_COLUMNS].clip(0.0, 1.0)


def assert_no_lookahead(
    original: pd.DataFrame,
    altered: pd.DataFrame,
    check_dates: int = 20,
) -> bool:
    """Sanity check that changing future rows did not alter earlier factor values."""
    common = original.index.intersection(altered.index)
    if len(common) <= check_dates:
        return False
    before_change = common[: -check_dates]
    differences = (
        original.loc[before_change, FACTOR_COLUMNS]
        - altered.loc[before_change, FACTOR_COLUMNS]
    ).abs()
    return bool((differences.fillna(0.0) <= 1e-12).all().all())


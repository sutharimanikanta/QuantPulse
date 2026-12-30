"""Resilient market-data loading and local cache management."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yfinance as yf

LOGGER = logging.getLogger(__name__)
OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def normalize_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a clean, timezone-naive daily OHLCV frame."""
    if frame.empty:
        raise ValueError("Downloaded data is empty.")
    if isinstance(frame.columns, pd.MultiIndex):
        frame = frame.copy()
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.rename(columns={str(c).title(): c for c in frame.columns})
    frame.columns = [str(column).title() for column in frame.columns]
    missing = [column for column in OHLCV_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"OHLCV data is missing columns: {missing}")
    frame = frame[OHLCV_COLUMNS].copy()
    for column in OHLCV_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    frame.index = index.tz_convert(None).normalize()
    frame = frame.loc[~frame.index.duplicated(keep="last")]
    frame = frame.sort_index().dropna(subset=["Open", "High", "Low", "Close"])
    if frame.empty:
        raise ValueError("No valid OHLCV rows remain after normalization.")
    frame.index.name = "Date"
    return frame


def apply_documented_adjustments(
    frame: pd.DataFrame,
    adjustments: list[dict[str, Any]],
) -> pd.DataFrame:
    """Apply only explicitly declared price/volume source corrections."""
    adjusted = frame.copy()
    for item in adjustments:
        start = pd.Timestamp(item["start"])
        end = pd.Timestamp(item["end"])
        mask = (adjusted.index >= start) & (adjusted.index <= end)
        if not mask.any():
            continue
        price_multiplier = float(item.get("price_multiplier", 1.0))
        volume_multiplier = float(item.get("volume_multiplier", 1.0))
        first_position = adjusted.index.get_loc(adjusted.index[mask][0])
        if first_position > 0 and price_multiplier != 1.0:
            previous_close = float(adjusted["Close"].iloc[first_position - 1])
            first_close = float(adjusted.loc[mask, "Close"].iloc[0])
            already_corrected = first_close / previous_close >= 0.5
            if already_corrected:
                continue
        adjusted.loc[mask, ["Open", "High", "Low", "Close"]] *= price_multiplier
        adjusted.loc[mask, "Volume"] *= volume_multiplier
        LOGGER.warning(
            "Applied documented data adjustment from %s to %s: %s",
            start.date(),
            end.date(),
            item.get("reason", "no reason supplied"),
        )
    return adjusted


def validate_continuity(
    frame: pd.DataFrame,
    *,
    max_close_change: float = 0.35,
) -> pd.DataFrame:
    """Reject unexplained OHLC discontinuities while exposing diagnostics."""
    invalid = (
        frame[["Open", "High", "Low", "Close"]].le(0)
        | ~np.isfinite(frame[["Open", "High", "Low", "Close"]].to_numpy())
    )
    if invalid.any(axis=None):
        raise ValueError("OHLC data contains invalid non-positive prices.")
    if (frame["High"] < frame[["Open", "Close", "Low"]].max(axis=1)).any():
        raise ValueError("OHLC invariant failed: High is below Open/Close/Low.")
    if (frame["Low"] > frame[["Open", "Close", "High"]].min(axis=1)).any():
        raise ValueError("OHLC invariant failed: Low is above Open/Close/High.")
    close_change = frame["Close"].pct_change().abs()
    breaches = close_change[close_change > max_close_change]
    if not breaches.empty:
        dates = ", ".join(date.strftime("%Y-%m-%d") for date in breaches.index[:8])
        raise ValueError(
            f"Unresolved close discontinuity above {max_close_change:.0%}: {dates}"
        )
    return frame


def _safe_symbol(symbol: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in symbol).strip("_")


def _write_cache(
    raw_frame: pd.DataFrame,
    processed_frame: pd.DataFrame,
    symbol: str,
    data_dir: Path,
) -> None:
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    name = _safe_symbol(symbol)
    raw_csv = raw_dir / f"{name}.csv"
    if not raw_csv.exists():
        raw_frame.to_csv(raw_csv, index=True)
    processed_frame.to_csv(processed_dir / f"{name}.csv", index=True)
    if not _parquet_available():
        LOGGER.info("Parquet support unavailable; CSV cache is the active format.")
        return
    for cache_path, frame in (
        (raw_dir / f"{name}.parquet", raw_frame),
        (processed_dir / f"{name}.parquet", processed_frame),
    ):
        try:
            if cache_path.parent == raw_dir and cache_path.exists():
                continue
            frame.to_parquet(cache_path, index=True)
        except Exception as exc:
            LOGGER.warning("Could not write Parquet cache %s: %s", cache_path, exc)


def _read_cached(symbol: str, data_dir: Path) -> pd.DataFrame:
    name = _safe_symbol(symbol)
    candidates = [
        (data_dir / "processed" / f"{name}.csv", "csv"),
        (data_dir / "raw" / f"{name}.csv", "csv"),
    ]
    if _parquet_available():
        candidates = [
            (data_dir / "processed" / f"{name}.parquet", "parquet"),
            (data_dir / "processed" / f"{name}.csv", "csv"),
            (data_dir / "raw" / f"{name}.parquet", "parquet"),
            (data_dir / "raw" / f"{name}.csv", "csv"),
        ]
    for cache_path, file_type in candidates:
        if not cache_path.exists():
            continue
        try:
            if file_type == "parquet":
                frame = pd.read_parquet(cache_path)
            else:
                frame = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return normalize_ohlcv(frame)
        except Exception as exc:
            LOGGER.warning("Could not read cache %s for %s: %s", cache_path, symbol, exc)
    raise FileNotFoundError(
        f"No usable offline cache found for {symbol} under {data_dir / 'raw'} "
        f"or {data_dir / 'processed'}."
    )


def _bound_dates(
    frame: pd.DataFrame, start: Optional[str], end: Optional[str]
) -> pd.DataFrame:
    if start is not None:
        frame = frame.loc[frame.index >= pd.Timestamp(start)]
    if end is not None:
        frame = frame.loc[frame.index < pd.Timestamp(end)]
    if frame.empty:
        raise ValueError("No cached rows remain within the requested date range.")
    return frame


def _download(symbol: str, start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    return yf.download(
        symbol,
        start=start,
        end=end,
        auto_adjust=True,
        multi_level_index=False,
        progress=False,
        threads=False,
    )


def load_symbol(
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    *,
    offline: bool = False,
    data_dir: Path | str = Path("data"),
    retries: int = 3,
    backoff_seconds: float = 1.0,
    adjustments: list[dict[str, Any]] | None = None,
    max_close_change: float | None = None,
) -> pd.DataFrame:
    """Load a symbol, using network download first unless offline is requested."""
    data_dir = Path(data_dir)
    def prepare(frame: pd.DataFrame) -> pd.DataFrame:
        normalized = normalize_ohlcv(frame)
        normalized = apply_documented_adjustments(normalized, adjustments or [])
        if max_close_change is not None:
            validate_continuity(normalized, max_close_change=max_close_change)
        return normalized

    if offline:
        return prepare(_bound_dates(_read_cached(symbol, data_dir), start, end))

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            raw_frame = _download(symbol, start, end)
            frame = prepare(raw_frame)
            _write_cache(raw_frame, frame, symbol, data_dir)
            return frame
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                delay = backoff_seconds * (2**attempt)
                LOGGER.warning(
                    "Download attempt %d/%d for %s failed (%s); retrying in %.1fs",
                    attempt + 1,
                    retries,
                    symbol,
                    exc,
                    delay,
                )
                time.sleep(delay)

    LOGGER.warning("All downloads failed for %s; using local cache", symbol)
    try:
        return prepare(_bound_dates(_read_cached(symbol, data_dir), start, end))
    except FileNotFoundError:
        raise RuntimeError(
            f"Unable to load {symbol} from yfinance and no local cache exists."
        ) from last_error


def load_market_data(
    symbol: str,
    benchmark: str,
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
    offline: bool = False,
    data_dir: Path | str = Path("data"),
    data_quality: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load target and benchmark while retaining only common trading dates."""
    quality = data_quality or {}
    adjustments = quality.get("adjustments", {})
    max_close_change = quality.get("max_close_change")
    safe_benchmark = _safe_symbol(benchmark)
    asset = load_symbol(
        symbol,
        start,
        end,
        offline=offline,
        data_dir=data_dir,
        adjustments=adjustments.get(_safe_symbol(symbol), []),
        max_close_change=max_close_change,
    )
    index = load_symbol(
        benchmark,
        start,
        end,
        offline=offline,
        data_dir=data_dir,
        adjustments=adjustments.get(safe_benchmark, []),
        max_close_change=max_close_change,
    )
    common_dates = asset.index.intersection(index.index)
    if common_dates.empty:
        raise ValueError("Asset and benchmark have no common dates.")
    return asset.loc[common_dates], index.loc[common_dates]


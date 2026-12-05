"""Feature engineering on the long table.

All per-station features (lags, rolling windows, FFT) are computed inside each station's own
time series and only look backwards in time.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _check_sorted(df: pd.DataFrame) -> None:
    order = df[["station", "timestamp"]]
    if not order.equals(order.sort_values(["station", "timestamp"])):
        raise ValueError("expected rows sorted by station, then timestamp")


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add sin/cos encodings of hour of day, day of year, month and weekday."""
    df = df.copy()
    ts = df["timestamp"].dt
    cycles = {
        "hour": (ts.hour, 24),
        "doy": (ts.dayofyear, 365),
        "month": (ts.month, 12),
        "weekday": (ts.weekday, 7),
    }
    for name, (values, period) in cycles.items():
        angle = 2 * np.pi * values / period
        df[f"{name}_sin"] = np.sin(angle)
        df[f"{name}_cos"] = np.cos(angle)
    return df


def add_lag_features(df: pd.DataFrame, columns: list[str], lags: list[int]) -> pd.DataFrame:
    """Add `<col>_lag_<k>`: the value k hours earlier at the same station."""
    _check_sorted(df)
    df = df.copy()
    grouped = df.groupby("station", sort=False)
    for col in columns:
        for lag in lags:
            df[f"{col}_lag_{lag}"] = grouped[col].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, columns: list[str], window: int) -> pd.DataFrame:
    """Add trailing rolling mean, std and sum over `window` hours per station."""
    _check_sorted(df)
    df = df.copy()
    grouped = df.groupby("station", sort=False)
    for col in columns:
        rolling = grouped[col].rolling(window=window)
        for stat in ("mean", "std", "sum"):
            df[f"{col}_rolling_{stat}"] = getattr(rolling, stat)().reset_index(level=0, drop=True)
    return df


def trailing_fft_magnitudes(values: np.ndarray, window: int, n_components: int) -> np.ndarray:
    """Magnitudes of FFT components 1..n over the trailing `window` values at each step.

    Rows with fewer than `window` past values are NaN.
    """
    if n_components > window // 2:
        raise ValueError("n_components must be <= window // 2")
    out = np.full((len(values), n_components), np.nan)
    if len(values) >= window:
        windows = np.lib.stride_tricks.sliding_window_view(values, window)
        mags = np.abs(np.fft.rfft(windows, axis=1))[:, 1 : n_components + 1]
        out[window - 1 :] = mags
    return out


def add_fft_features(
    df: pd.DataFrame, columns: list[str], window: int, n_components: int
) -> pd.DataFrame:
    """Add `<col>_fft_mag<k>` from a trailing-window FFT per station."""
    _check_sorted(df)
    df = df.copy()
    groups = df.groupby("station", sort=False).indices
    for col in columns:
        result = np.full((len(df), n_components), np.nan)
        values = df[col].to_numpy(dtype=float)
        for idx in groups.values():
            result[idx] = trailing_fft_magnitudes(values[idx], window, n_components)
        for k in range(n_components):
            df[f"{col}_fft_mag{k + 1}"] = result[:, k]
    return df


def build_tabular_features(
    df: pd.DataFrame, fcfg: dict[str, Any], stations: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Build the XGBoost feature table. Returns the frame and the feature column names."""
    df = df.sort_values(["station", "timestamp"]).reset_index(drop=True)
    df = add_time_features(df)
    before = set(df.columns)
    seq = fcfg["sequence_columns"]
    df = add_lag_features(df, seq, fcfg["lags"])
    df = add_rolling_features(df, seq, fcfg["rolling_window"])
    if fcfg["fft"]["enabled"]:
        df = add_fft_features(df, seq, fcfg["fft"]["window"], fcfg["fft"]["n_components"])
    generated = [c for c in df.columns if c not in before]
    codes = {s: i for i, s in enumerate(stations)}
    df["station_code"] = df["station"].map(codes)
    if df["station_code"].isna().any():
        raise ValueError("found stations not seen in training")
    feature_cols = ["station_code", *fcfg["base_columns"], *fcfg["time_columns"], *generated]
    return df, feature_cols

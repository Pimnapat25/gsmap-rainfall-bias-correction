"""Reference corrections: raw GSMaP and per-station empirical quantile mapping."""

from __future__ import annotations

import numpy as np
import pandas as pd


def quantile_mapping(
    fit_df: pd.DataFrame, apply_df: pd.DataFrame, n_quantiles: int, min_samples: int = 10
) -> np.ndarray:
    """Map GSMaP values onto the gauge distribution, one mapping per station.

    The mapping is fitted on `fit_df` (columns station, gsmap, obs) and applied to
    `apply_df["gsmap"]`. Values outside the fitted range are clamped to the end quantiles.
    Stations with fewer than `min_samples` fitting pairs keep the raw GSMaP value.
    """
    qs = np.linspace(0.0, 1.0, n_quantiles)
    fit = fit_df.dropna(subset=["gsmap", "obs"])
    tables = {
        station: (np.quantile(part["gsmap"], qs), np.quantile(part["obs"], qs))
        for station, part in fit.groupby("station")
        if len(part) >= min_samples
    }
    out = apply_df["gsmap"].to_numpy(dtype=float).copy()
    for station, idx in apply_df.groupby("station").indices.items():
        if station in tables:
            src_q, dst_q = tables[station]
            out[idx] = np.interp(out[idx], src_q, dst_q)
    return out

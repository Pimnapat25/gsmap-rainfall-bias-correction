"""Time-ordered train/validation split."""

from __future__ import annotations

import pandas as pd


def time_split_mask(timestamps: pd.Series, val_fraction: float) -> tuple[pd.Series, pd.Timestamp]:
    """Mark the earliest (1 - val_fraction) of unique timestamps as training.

    Returns a boolean mask (True = train) and the first validation timestamp.
    """
    unique = pd.Series(timestamps.unique()).sort_values().reset_index(drop=True)
    n_train = int(round(len(unique) * (1 - val_fraction)))
    if not 0 < n_train < len(unique):
        raise ValueError("val_fraction leaves an empty train or validation split")
    cutoff = unique.iloc[n_train]
    return timestamps < cutoff, cutoff

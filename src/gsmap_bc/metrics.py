"""Competition metric."""

from __future__ import annotations

import numpy as np


def pbias_abs(pred: np.ndarray, obs: np.ndarray) -> float:
    """PBIASabs = 100 * sum|pred - obs| / sum(obs), over pairs where both are finite."""
    pred = np.asarray(pred, dtype=float)
    obs = np.asarray(obs, dtype=float)
    valid = np.isfinite(pred) & np.isfinite(obs)
    total = obs[valid].sum()
    if total == 0:
        raise ValueError("sum of observed rainfall is zero")
    return float(100.0 * np.abs(pred[valid] - obs[valid]).sum() / total)

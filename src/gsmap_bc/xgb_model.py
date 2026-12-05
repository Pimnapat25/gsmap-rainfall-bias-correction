"""XGBoost regressor on per-station tabular features, predicting gauge rainfall directly."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


def fit_xgb(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    cfg: dict[str, Any],
) -> XGBRegressor:
    """Fit on rows with a known gauge value; early-stop on the validation rows."""
    xcfg = cfg["xgb"]
    tr = train_df.dropna(subset=["obs"])
    va = val_df.dropna(subset=["obs"])
    model = XGBRegressor(
        **xcfg["params"],
        random_state=cfg["seed"],
        early_stopping_rounds=xcfg["early_stopping_rounds"],
        eval_metric="rmse",
    )
    model.fit(
        tr[feature_cols],
        tr["obs"],
        eval_set=[(va[feature_cols], va["obs"])],
        verbose=xcfg["verbose_every"],
    )
    return model


def predict_xgb(model: XGBRegressor, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Predicted gauge rainfall for each row of `df`."""
    return model.predict(df[feature_cols])


def save_xgb(out_dir: Path, model: XGBRegressor, meta: dict[str, Any]) -> None:
    """Save the booster as JSON plus the feature list and station order."""
    model.save_model(out_dir / "xgb_model.json")
    (out_dir / "xgb_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_xgb(out_dir: Path) -> tuple[XGBRegressor, dict[str, Any]]:
    """Load what `save_xgb` wrote."""
    model = XGBRegressor()
    model.load_model(out_dir / "xgb_model.json")
    meta = json.loads((out_dir / "xgb_meta.json").read_text(encoding="utf-8"))
    return model, meta

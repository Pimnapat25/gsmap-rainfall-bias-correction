"""Train and evaluate entry points shared by the scripts. The model is chosen by `cfg["model"]`."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gsmap_bc.baselines import quantile_mapping
from gsmap_bc.config import set_seed
from gsmap_bc.data import (
    align_to_template,
    load_period,
    load_stations,
    long_to_wide,
    read_wide,
    write_synthetic_dataset,
)
from gsmap_bc.features import add_time_features, build_tabular_features
from gsmap_bc.gnn import fit_gnn, load_gnn, predict_gnn, save_gnn
from gsmap_bc.metrics import pbias_abs
from gsmap_bc.split import time_split_mask
from gsmap_bc.xgb_model import fit_xgb, load_xgb, predict_xgb, save_xgb


def prepare_dry_run(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write a synthetic dataset to a temp folder and point the config at it."""
    root = Path(tempfile.mkdtemp(prefix="gsmap_bc_dry_"))
    d = cfg["dry_run"]
    write_synthetic_dataset(
        root,
        d["n_stations"],
        d["n_train_hours"],
        d["n_test_hours"],
        cfg["data"]["train_period"],
        cfg["data"]["test_period"],
        cfg["seed"],
    )
    cfg["data"]["dir"] = str(root)
    cfg["data"]["test_obs"] = str(root / "Test" / f"HII_station_{cfg['data']['test_period']}.csv")
    cfg["output_dir"] = str(root / "outputs" / cfg["model"])
    return cfg


def postprocess(values: np.ndarray, zero_below: float, round_decimals: int) -> np.ndarray:
    """Round, then set values <= `zero_below` (including negatives) to 0."""
    out = np.round(np.asarray(values, dtype=float), round_decimals)
    out[out <= zero_below] = 0.0
    return out


def _features(cfg: dict[str, Any], df: pd.DataFrame, stations: list[str]):
    if cfg["model"] == "xgb":
        return build_tabular_features(df, cfg["features"], stations)
    return add_time_features(df), None


def _compare(
    cfg: dict[str, Any], fit_df: pd.DataFrame, eval_df: pd.DataFrame, pred: np.ndarray
) -> dict[str, float]:
    qm = quantile_mapping(fit_df, eval_df, cfg["baselines"]["n_quantiles"])
    return {
        "raw_gsmap": pbias_abs(eval_df["gsmap"].to_numpy(), eval_df["obs"].to_numpy()),
        "quantile_mapping": pbias_abs(qm, eval_df["obs"].to_numpy()),
        cfg["model"]: pbias_abs(pred, eval_df["obs"].to_numpy()),
    }


def _print_table(title: str, scores: dict[str, float]) -> None:
    print(f"\n{title} (PBIASabs %, lower is better)")
    for name, value in scores.items():
        print(f"  {name:<18} {value:8.2f}")


def run_train(cfg: dict[str, Any]) -> dict[str, float]:
    """Train the configured model on the training period with a time-ordered validation split.

    Saves the model to `cfg["output_dir"]` and returns validation PBIASabs for the raw GSMaP,
    quantile-mapping and model predictions.
    """
    set_seed(cfg["seed"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_stations(Path(cfg["data"]["dir"]) / cfg["data"]["stations_file"])
    df = load_period(cfg, "train", with_obs=True)
    stations = sorted(df["station"].unique())
    df, feature_cols = _features(cfg, df, stations)

    is_train, cutoff = time_split_mask(df["timestamp"], cfg["split"]["val_fraction"])
    train_df, val_df = df[is_train].reset_index(drop=True), df[~is_train].reset_index(drop=True)
    print(f"train rows: {len(train_df)}, validation rows: {len(val_df)}, val starts {cutoff}")

    if cfg["model"] == "gnn":
        model, artifacts, history = fit_gnn(train_df, val_df, meta, cfg)
        save_gnn(str(out_dir / "gnn.pt"), model, artifacts)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        pred = predict_gnn(model, artifacts, val_df, cfg)
    else:
        model = fit_xgb(train_df, val_df, feature_cols, cfg)
        save_xgb(out_dir, model, {"feature_cols": feature_cols, "stations": stations})
        pred = predict_xgb(model, val_df, feature_cols)

    pred = postprocess(pred, **cfg["postprocess"])
    scores = _compare(cfg, train_df, val_df, pred)
    _print_table("Validation (last part of the training period)", scores)
    (out_dir / "val_metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def run_evaluate(cfg: dict[str, Any]) -> dict[str, float] | None:
    """Predict the test period with a trained model and write a submission-format CSV.

    If `cfg["data"]["test_obs"]` points to a gauge file for the test period, also report
    PBIASabs against it for raw GSMaP, quantile mapping (fitted on the training period) and
    the model.
    """
    set_seed(cfg["seed"])
    out_dir = Path(cfg["output_dir"])
    data_dir = Path(cfg["data"]["dir"])
    test_df = load_period(cfg, "test", with_obs=False)

    if cfg["model"] == "gnn":
        model, artifacts = load_gnn(str(out_dir / "gnn.pt"), cfg)
        test_df, _ = _features(cfg, test_df, artifacts["stations"])
        pred = predict_gnn(model, artifacts, test_df, cfg)
    else:
        model, meta = load_xgb(out_dir)
        test_df, _ = _features(cfg, test_df, meta["stations"])
        pred = predict_xgb(model, test_df, meta["feature_cols"])

    test_df = test_df.assign(pred=postprocess(pred, **cfg["postprocess"]))
    wide = long_to_wide(test_df, "pred")
    template = data_dir / cfg["data"]["sample_submission"]
    if template.exists():
        wide = align_to_template(wide, template)
    wide.to_csv(out_dir / "submission.csv", index=False)
    print(f"wrote {out_dir / 'submission.csv'}")

    if not cfg["data"].get("test_obs"):
        return None
    obs = read_wide(cfg["data"]["test_obs"], "obs")
    eval_df = test_df.merge(obs, on=["timestamp", "station"], how="inner")
    train_df = load_period(cfg, "train", with_obs=True)
    scores = _compare(cfg, train_df, eval_df, eval_df["pred"].to_numpy())
    _print_table("Test period", scores)
    (out_dir / "test_metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores

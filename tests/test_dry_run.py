"""Unit checks plus an end-to-end dry run of both models on synthetic data (CPU, no network)."""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from gsmap_bc.config import load_config
from gsmap_bc.data import load_period, long_to_wide, read_wide, write_synthetic_dataset
from gsmap_bc.features import add_lag_features, trailing_fft_magnitudes
from gsmap_bc.gnn import GNNBiasCorrector
from gsmap_bc.graph import batch_graph, build_knn_graph
from gsmap_bc.metrics import pbias_abs
from gsmap_bc.pipeline import postprocess, prepare_dry_run, run_evaluate, run_train
from gsmap_bc.split import time_split_mask

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [ROOT / "configs" / "gnn.yaml", ROOT / "configs" / "xgb.yaml"]


def test_pbias_abs():
    assert pbias_abs(np.array([1.0, 3.0, np.nan]), np.array([2.0, 2.0, 5.0])) == 50.0


def test_postprocess_rounds_then_zeroes_small_and_negative():
    out = postprocess(np.array([-0.4, 0.06, 0.14, 0.26]), zero_below=0.1, round_decimals=1)
    assert out.tolist() == [0.0, 0.0, 0.0, 0.3]


def test_time_split_is_ordered():
    ts = pd.Series(pd.date_range("2020-01-01", periods=10, freq="h").repeat(3))
    mask, cutoff = time_split_mask(ts, 0.2)
    assert ts[mask].max() < cutoff <= ts[~mask].min()
    assert mask.sum() == 24


def test_knn_graph_and_batching():
    coords = np.array([[0.0, 0.0], [0.0, 0.1], [0.0, 0.3], [5.0, 5.0]])
    ei, ew = build_knn_graph(coords, k=2, sigma=0.1)
    assert ei.shape == (2, 8)
    assert (ei[0] != ei[1]).all()
    assert ei[:, 0].tolist() == [1, 0]
    assert math.isclose(ew[0].item(), math.exp(-0.5), rel_tol=1e-5)
    bei, bew = batch_graph(ei, ew, batch_size=3, n_nodes=4)
    assert bei.shape == (2, 24) and bew.shape == (24,)
    assert bei.max().item() == 11


def test_edge_weight_changes_gnn_output():
    torch.manual_seed(0)
    model = GNNBiasCorrector(3, hidden_dim=8, heads=2, dropout=0.0, use_edge_weight=True).eval()
    ei, ew = build_knn_graph(np.random.default_rng(0).uniform(size=(6, 2)), k=3, sigma=0.5)
    x = torch.randn(6, 3)
    assert not torch.allclose(model(x, ei, ew), model(x, ei, ew * 0.1))


def test_lags_and_fft_stay_inside_station():
    df = pd.DataFrame(
        {
            "station": ["A"] * 3 + ["B"] * 3,
            "timestamp": list(pd.date_range("2020-01-01", periods=3, freq="h")) * 2,
            "x": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        }
    )
    lagged = add_lag_features(df, ["x"], [1])
    assert np.isnan(lagged.loc[3, "x_lag_1"])
    assert lagged.loc[4, "x_lag_1"] == 10.0
    mags = trailing_fft_magnitudes(np.arange(8, dtype=float), window=4, n_components=1)
    assert np.isnan(mags[:3]).all() and np.isfinite(mags[3:]).all()


def test_wide_long_round_trip(tmp_path):
    write_synthetic_dataset(tmp_path, 3, 10, 5, "2015-2020", "2021-2024", seed=0)
    path = tmp_path / "Train" / "GSMap_now_station_2015-2020.csv"
    long = read_wide(path, "gsmap")
    assert long.shape == (30, 3)
    wide = long_to_wide(long, "gsmap")
    original = pd.read_csv(path)
    assert list(wide.columns[1:]) == list(original.columns)
    np.testing.assert_allclose(wide[original.columns[4:]].to_numpy(), original.iloc[:, 4:])
    cfg = {"data": {"dir": str(tmp_path), "train_period": "2015-2020", "test_period": "2021-2024"}}
    assert set(load_period(cfg, "train", with_obs=True).columns) == {
        "timestamp",
        "station",
        "gsmap",
        "obs",
        "temperature",
        "pressure",
        "humidity",
    }


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.stem)
def test_dry_run_in_process(config):
    cfg = prepare_dry_run(load_config(config, dry_run=True))
    val_scores = run_train(cfg)
    test_scores = run_evaluate(cfg)
    for scores in (val_scores, test_scores):
        assert set(scores) == {"raw_gsmap", "quantile_mapping", cfg["model"]}
        assert all(np.isfinite(v) for v in scores.values())
    submission = pd.read_csv(Path(cfg["output_dir"]) / "submission.csv")
    assert submission.shape == (48, 5 + 20)
    assert submission.iloc[:, 5:].notna().all().all()


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.stem)
def test_evaluate_script_dry_run(config):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "evaluate.py"),
            "--config",
            str(config),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "Test period" in result.stdout

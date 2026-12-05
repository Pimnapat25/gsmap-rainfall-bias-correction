"""Loading the competition's wide station files into one long table, and writing results back.

Every variable file is wide: `Year, Month, Day, Hour` plus one column per station code.
The long table has one row per (timestamp, station).
"""

from __future__ import annotations

from functools import reduce
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TIME_COLS = ["Year", "Month", "Day", "Hour"]
KEYS = ["timestamp", "station"]

# long-table column -> file stem
VARIABLES = {
    "gsmap": "GSMap_now_station",
    "obs": "HII_station",
    "temperature": "Temperature",
    "pressure": "Pressure",
    "humidity": "Humidity",
}


def read_wide(path: str | Path, value_name: str) -> pd.DataFrame:
    """Read one wide station file and melt it to columns `timestamp, station, <value_name>`."""
    df = pd.read_csv(path).drop(columns=["index"], errors="ignore")
    timestamps = pd.to_datetime(df[TIME_COLS])
    df = df.drop(columns=TIME_COLS)
    df.insert(0, "timestamp", timestamps)
    return df.melt(id_vars="timestamp", var_name="station", value_name=value_name)


def period_files(cfg: dict[str, Any], split: str) -> dict[str, Path]:
    """Paths of the variable files for `split` ('train' or 'test')."""
    data_dir = Path(cfg["data"]["dir"])
    folder = "Train" if split == "train" else "Test"
    period = cfg["data"][f"{split}_period"]
    return {var: data_dir / folder / f"{stem}_{period}.csv" for var, stem in VARIABLES.items()}


def load_period(cfg: dict[str, Any], split: str, with_obs: bool) -> pd.DataFrame:
    """Load and inner-join all variables of one period, sorted by station then time."""
    files = period_files(cfg, split)
    names = [v for v in VARIABLES if with_obs or v != "obs"]
    frames = [read_wide(files[v], v) for v in names]
    df = reduce(lambda a, b: a.merge(b, on=KEYS, how="inner"), frames)
    return df.sort_values(["station", "timestamp"]).reset_index(drop=True)


def load_stations(path: str | Path) -> pd.DataFrame:
    """Station coordinates indexed by station code, columns `lat`, `long`."""
    meta = pd.read_csv(path)
    return meta.rename(columns={"Station": "station"}).set_index("station")[["lat", "long"]]


def long_to_wide(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Pivot a long table back to the submission layout: index, Year, Month, Day, Hour, stations."""
    wide = df.pivot(index="timestamp", columns="station", values=value_col).sort_index()
    ts = wide.index
    head = pd.DataFrame(
        {
            "index": [f"{t.year}-{t.month}-{t.day}-{t.hour}" for t in ts],
            "Year": ts.year,
            "Month": ts.month,
            "Day": ts.day,
            "Hour": ts.hour,
        }
    )
    wide = wide.reset_index(drop=True)
    wide.columns.name = None
    return pd.concat([head, wide], axis=1)


def align_to_template(wide: pd.DataFrame, template_path: str | Path) -> pd.DataFrame:
    """Reorder rows and columns of `wide` to match the sample submission file."""
    template = pd.read_csv(template_path)
    out = template[["index", *TIME_COLS]].merge(
        wide.drop(columns=["index"]), on=TIME_COLS, how="left"
    )
    return out[list(template.columns)]


def write_synthetic_dataset(
    root: str | Path,
    n_stations: int,
    n_train_hours: int,
    n_test_hours: int,
    train_period: str,
    test_period: str,
    seed: int,
) -> None:
    """Write random files with the competition's layout, for dry runs and tests.

    Values are random draws; they only mimic the file structure (mostly-zero rainfall with
    a per-station multiplicative GSMaP error), not the real data.
    """
    root = Path(root)
    (root / "Train").mkdir(parents=True, exist_ok=True)
    (root / "Test").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    stations = [f"S{i:03d}" for i in range(n_stations)]
    pd.DataFrame(
        {
            "Station": stations,
            "long": rng.uniform(98.0, 105.0, n_stations),
            "lat": rng.uniform(6.0, 20.0, n_stations),
        }
    ).to_csv(root / "Coor_HII_495sta.csv", index=False)

    total = n_train_hours + n_test_hours
    times = pd.date_range("2020-12-01", periods=total, freq="h")
    shape = (total, n_stations)
    hours = np.arange(total)[:, None]
    temperature = 27 + 4 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 1, shape)
    humidity = np.clip(75 - 2 * (temperature - 27) + rng.normal(0, 3, shape), 0, 100)
    pressure = 1008 + rng.normal(0, 2, shape)
    wet = rng.random(shape) < 0.2
    obs = np.where(wet, rng.gamma(0.8, 3.0, shape), 0.0).round(1)
    scale = rng.uniform(0.3, 1.5, n_stations)
    gsmap = np.clip(obs * scale + rng.normal(0, 0.3, shape), 0, None).round(1)
    arrays = {
        "gsmap": gsmap,
        "obs": obs,
        "temperature": temperature.round(1),
        "pressure": pressure.round(2),
        "humidity": humidity.round(1),
    }

    def frame(values: np.ndarray, sl: slice) -> pd.DataFrame:
        t = times[sl]
        out = pd.DataFrame(values[sl], columns=stations)
        for name, part in zip(TIME_COLS, [t.year, t.month, t.day, t.hour], strict=True):
            out.insert(TIME_COLS.index(name), name, part)
        return out

    train_sl, test_sl = slice(0, n_train_hours), slice(n_train_hours, total)
    for var, stem in VARIABLES.items():
        frame(arrays[var], train_sl).to_csv(
            root / "Train" / f"{stem}_{train_period}.csv", index=False
        )
        frame(arrays[var], test_sl).to_csv(root / "Test" / f"{stem}_{test_period}.csv", index=False)

    template = frame(np.zeros(shape), test_sl)
    t = times[test_sl]
    template.insert(0, "index", [f"{x.year}-{x.month}-{x.day}-{x.hour}" for x in t])
    template.to_csv(root / "sample_submission.csv", index=False)

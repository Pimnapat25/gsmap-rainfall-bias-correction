"""Config loading and seeding."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `base` with `override` merged in recursively."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, dry_run: bool = False) -> dict[str, Any]:
    """Load a YAML config. With `dry_run`, merge the config's `dry_run.overrides` block."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if dry_run:
        cfg = deep_update(cfg, cfg["dry_run"]["overrides"])
    return cfg


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

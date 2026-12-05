import importlib

import pytest

MODULES = [
    "gsmap_bc",
    "gsmap_bc.baselines",
    "gsmap_bc.config",
    "gsmap_bc.data",
    "gsmap_bc.features",
    "gsmap_bc.gnn",
    "gsmap_bc.graph",
    "gsmap_bc.metrics",
    "gsmap_bc.pipeline",
    "gsmap_bc.split",
    "gsmap_bc.xgb_model",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)

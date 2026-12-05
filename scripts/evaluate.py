"""Predict the test period with a trained model, write the submission CSV, and score it if
gauge data for the test period is configured (`data.test_obs`).

    python scripts/evaluate.py --config configs/gnn.yaml
    python scripts/evaluate.py --config configs/gnn.yaml --dry-run

With --dry-run a tiny model is first trained on synthetic data, then evaluated.
"""

from __future__ import annotations

import argparse

from gsmap_bc.config import load_config
from gsmap_bc.pipeline import prepare_dry_run, run_evaluate, run_train


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--dry-run", action="store_true", help="synthetic data, tiny model, a couple of steps"
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config, dry_run=args.dry_run)
    if args.dry_run:
        cfg = prepare_dry_run(cfg)
        run_train(cfg)
    run_evaluate(cfg)


if __name__ == "__main__":
    main()

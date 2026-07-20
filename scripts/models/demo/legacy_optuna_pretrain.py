"""Retrain the archived, fully evaluated Optuna parameter set as a demo.

This script is intentionally separated from the official pretraining entry
point. It reuses only the historical network/optimizer hyperparameters and
trains them on the current QM9 dataset with the same seed and split as the
official run, making the resulting comparison about hyperparameters rather
than about different dataset versions.
"""

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.models.gnn_pretrain_onqm9 import load_config, pretrain_on_qm9


DEFAULT_CONFIG = (
    PROJECT_ROOT
    / "history"
    / "2026-07-16_before_retraining"
    / "models"
    / "params"
    / "optuna_best_config.json"
)
DEFAULT_DATASET = PROJECT_ROOT / "data" / "qm9_prepared.joblib"
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "demo" / "legacy_optuna_pretrain"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Demo-only retraining of the archived complete Optuna best "
            "hyperparameter set on the current QM9 dataset."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    dataset_path = args.dataset.resolve()
    output_dir = args.output_dir.resolve()

    if not config_path.exists():
        raise SystemExit(f"Historical config not found: {config_path}")
    if not dataset_path.exists():
        raise SystemExit(f"Dataset not found: {dataset_path}")

    print("=" * 72)
    print("LEGACY OPTUNA HYPERPARAMETER PRETRAINING DEMO")
    print("=" * 72)
    print("This is not the official model workflow.")
    print(f"Historical parameter source: {config_path}")
    print(f"Current comparison dataset:  {dataset_path}")
    print(f"Isolated demo output:        {output_dir}")

    success = pretrain_on_qm9(
        dataset_path=dataset_path,
        config=load_config(config_path),
        num_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        run_name="legacy_fully_evaluated_optuna_best",
        run_role="legacy_demo",
        config_path=config_path,
        model_path=output_dir / "qm9_pretrained_legacy.pt",
        artifact_dir=output_dir,
        strict_config=False,
        log_every=args.log_every,
    )
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

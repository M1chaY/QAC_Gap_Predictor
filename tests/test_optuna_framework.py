import tempfile
import unittest
from pathlib import Path

import optuna
import pandas as pd

from qac_gap.training.optuna_gnn_framework import (
    SearchCallback,
    ensure_study_signature,
    sqlite_storage_url,
    summarize_study,
    validate_search_dataset,
)
from qac_gap.io.report_saver import save_optuna_results


class FakeDataset:
    def __init__(self, smiles):
        self.metadata = pd.DataFrame({"SMILES": smiles})
        self.info = {"smiles_col": "SMILES"}

    def __len__(self):
        return len(self.metadata)


class MetadataFreeDataset:
    def __len__(self):
        return 1


class OptunaFrameworkTests(unittest.TestCase):
    def test_duplicate_smiles_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate SMILES groups"):
            validate_search_dataset(FakeDataset(["C", "C"]))

    def test_missing_identity_metadata_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires metadata"):
            validate_search_dataset(MetadataFreeDataset())

    def test_pruned_trial_does_not_control_search_callback(self):
        saved_trial_numbers = []

        def save_callback(study, *_args):
            saved_trial_numbers.append(study.best_trial.number)

        callback = SearchCallback(
            dataset_info={},
            search_info={},
            output_dir=Path("."),
            patience=1,
            save_callback=save_callback,
        )

        def objective(trial):
            if trial.number == 0:
                trial.report(0.1, step=1)
                raise optuna.TrialPruned()
            return 0.2 if trial.number == 1 else 0.3

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=5, callbacks=[callback])

        self.assertEqual(saved_trial_numbers, [1])
        self.assertEqual(study.best_trial.number, 1)
        self.assertEqual(
            summarize_study(study),
            {
                "n_total_trials": 3,
                "n_completed_trials": 2,
                "n_pruned_trials": 1,
                "n_failed_trials": 0,
            },
        )

    def test_persisted_study_signature_must_match(self):
        study = optuna.create_study(direction="minimize")
        ensure_study_signature(study, {"dataset_sha256": "first"})
        ensure_study_signature(study, {"dataset_sha256": "first"})
        with self.assertRaisesRegex(ValueError, "different dataset"):
            ensure_study_signature(study, {"dataset_sha256": "second"})

    def test_sqlite_study_can_be_reloaded(self):
        with tempfile.TemporaryDirectory() as directory:
            storage_path = Path(directory) / "study.db"
            storage = optuna.storages.RDBStorage(
                url=sqlite_storage_url(storage_path)
            )
            try:
                first = optuna.create_study(
                    study_name="test-study",
                    storage=storage,
                    direction="minimize",
                )
                ensure_study_signature(first, {"dataset_sha256": "same"})
                second = optuna.load_study(
                    study_name="test-study",
                    storage=storage,
                )
                ensure_study_signature(second, {"dataset_sha256": "same"})

                self.assertTrue(storage_path.exists())
            finally:
                # SQLite files remain locked on Windows until SQLAlchemy's
                # pooled connections are explicitly released.
                storage.remove_session()
                storage.engine.dispose()

    def test_report_separates_search_and_retrained_validation(self):
        results = {
            "search_info": {
                "n_trials": 10,
                "num_epochs_per_trial": 2,
                "patience": 1,
                "batch_size": 4,
                "random_seed": 42,
                "base_unit": 16,
                "multiplier_range": [1, 8],
                "timestamp": "test",
            },
            "dataset_info": {
                "total_samples": 10,
                "train_samples": 7,
                "val_samples": 1,
                "test_samples": 2,
                "num_node_features": 9,
                "num_edge_features": 1,
                "num_global_features": 3,
            },
            "best_params": {
                "gat_dims": [16],
                "mlp_dims": [16, 16],
                "num_heads": 2,
                "dropout": 0.1,
                "lr": 0.001,
                "weight_decay": 0.0001,
            },
            "best_performance": {
                "search_best_val_mae": 0.1,
                "val_mae": 0.2,
                "test_r2": 0.8,
                "test_mae": 0.3,
                "test_rmse": 0.4,
            },
            "study_statistics": {
                "n_total_trials": 3,
                "n_completed_trials": 2,
                "n_pruned_trials": 1,
                "n_failed_trials": 0,
                "model_parameters": 100,
            },
        }

        with tempfile.TemporaryDirectory() as directory:
            _, report_path = save_optuna_results(results, directory)
            report = report_path.read_text(encoding="utf-8")

        self.assertIn("Best Optuna objective MAE | 0.1000", report)
        self.assertIn("Retrained-model validation MAE | 0.2000", report)

    def test_legacy_report_does_not_invent_retrained_validation(self):
        results = {
            "search_info": {
                "n_trials": 1,
                "num_epochs_per_trial": 2,
                "patience": 1,
                "batch_size": 4,
                "random_seed": 42,
                "timestamp": "legacy",
            },
            "dataset_info": {
                "total_samples": 3,
                "train_samples": 1,
                "val_samples": 1,
                "test_samples": 1,
                "num_node_features": 9,
                "num_edge_features": 1,
                "num_global_features": 3,
            },
            "best_params": {
                "gat_dims": [16],
                "mlp_dims": [16, 16],
                "num_heads": 2,
                "dropout": 0.1,
                "lr": 0.001,
                "weight_decay": 0.0001,
            },
            "best_performance": {
                "val_mae": 0.1,
                "test_r2": 0.8,
                "test_mae": 0.3,
                "test_rmse": 0.4,
            },
            "study_statistics": {
                "n_completed_trials": 1,
                "n_pruned_trials": 0,
                "model_parameters": 100,
            },
        }

        with tempfile.TemporaryDirectory() as directory:
            _, report_path = save_optuna_results(results, directory)
            report = report_path.read_text(encoding="utf-8")

        self.assertIn("Best Optuna objective MAE | 0.1000", report)
        self.assertIn("Retrained-model validation MAE | Pending", report)


if __name__ == "__main__":
    unittest.main()

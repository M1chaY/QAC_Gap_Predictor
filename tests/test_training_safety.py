import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from scripts.data.merge_qac_results import merge_datasets
from scripts.dataset_preparation.dataset_qac_workflow import cleaned_path_for
from scripts.models.gnn_pretrain_onqm9 import (
    build_split_indices,
    validate_legacy_parameter_config,
    validate_pretrain_config,
)
from scripts.models.plot_pretrain_results import resolve_evaluation_indices
from src.model.training import evaluate, train_epoch


class _DatasetInfo:
    num_node_features = 9
    num_edge_features = 1
    num_global_features = 3

    def __len__(self):
        return 10


def _final_config(dataset_hash: str) -> dict:
    return {
        "search_info": {
            "completed_at": "2026-07-17T12:00:00",
            "dataset_sha256": dataset_hash,
        },
        "dataset_info": {
            "dataset_sha256": dataset_hash,
            "total_samples": 10,
            "num_node_features": 9,
            "num_edge_features": 1,
            "num_global_features": 3,
        },
        "best_params": {"gat_dims": [16]},
        "best_performance": {
            "val_mae": 0.1,
            "test_r2": 0.8,
            "test_mae": 0.2,
            "test_rmse": 0.3,
        },
    }


class _SingleGraphModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, data):
        return self.value.expand(data.num_graphs, 1)


class TrainingSafetyTests(unittest.TestCase):
    def test_intermediate_optuna_config_is_rejected(self):
        config = _final_config("unused")
        config["search_info"].pop("completed_at")
        with self.assertRaisesRegex(ValueError, "intermediate snapshot"):
            validate_pretrain_config(config, Path("unused.joblib"), _DatasetInfo())

    def test_final_config_hash_and_dimensions_are_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "dataset.joblib"
            dataset_path.write_bytes(b"test dataset")
            digest = hashlib.sha256(b"test dataset").hexdigest()
            self.assertEqual(
                validate_pretrain_config(
                    _final_config(digest), dataset_path, _DatasetInfo()
                ),
                digest,
            )

            bad_config = _final_config(digest)
            bad_config["dataset_info"]["num_edge_features"] = 2
            with self.assertRaisesRegex(ValueError, "num_edge_features"):
                validate_pretrain_config(bad_config, dataset_path, _DatasetInfo())

    def test_legacy_parameters_check_features_without_claiming_dataset_match(self):
        config = {
            "dataset_info": {
                "total_samples": 30902,
                "num_node_features": 9,
                "num_edge_features": 1,
                "num_global_features": 3,
            },
            "best_params": {"gat_dims": [96, 112, 96]},
        }
        validate_legacy_parameter_config(config, _DatasetInfo())

        config["dataset_info"]["num_edge_features"] = 2
        with self.assertRaisesRegex(ValueError, "incompatible"):
            validate_legacy_parameter_config(config, _DatasetInfo())

    def test_pretrain_split_matches_legacy_search_split(self):
        train, val, test = build_split_indices(20, seed=42)
        expected = np.random.RandomState(42).permutation(20)
        np.testing.assert_array_equal(train, expected[:14])
        np.testing.assert_array_equal(val, expected[14:17])
        np.testing.assert_array_equal(test, expected[17:])

    def test_single_sample_batch_is_supported(self):
        graph = Data(x=torch.ones((1, 1)), y=torch.tensor([1.0]))
        loader = DataLoader([graph], batch_size=1)
        model = _SingleGraphModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loss = train_epoch(model, loader, optimizer, torch.device("cpu"))
        self.assertAlmostEqual(loss, 1.0)
        _, mae, _, predictions, targets = evaluate(
            model, loader, torch.device("cpu")
        )
        self.assertEqual(predictions.shape, (1,))
        self.assertEqual(targets.shape, (1,))
        self.assertAlmostEqual(mae, 0.9, places=6)

    def test_plot_prefers_saved_finetune_indices(self):
        checkpoint = {
            "finetune_info": {
                "seed": 999,
                "num_samples": 2,
                "train_indices": [7, 3],
                "test_indices": [0, 1, 2, 4, 5, 6, 8, 9],
            }
        }
        train, val, test = resolve_evaluation_indices(checkpoint, 10, "finetune")
        np.testing.assert_array_equal(train, [7, 3])
        self.assertEqual(len(val), 0)
        np.testing.assert_array_equal(test, [0, 1, 2, 4, 5, 6, 8, 9])

    def test_cleaner_filename_matches_workflow(self):
        self.assertEqual(
            cleaned_path_for("dataset_qac_c20_with_cid.csv"),
            "dataset_qac_c20_with_cid_cleaned.csv",
        )

    def test_merge_distinguishes_missing_key_from_missing_prediction(self):
        base = pd.DataFrame({"SMILES": ["A", "B", "C"], "CID": [1, 2, 3]})
        gap = pd.DataFrame(
            {
                "SMILES": ["A", "B"],
                "gap": [1.0, 2.0],
                "predicted_gap": [1.1, np.nan],
            }
        )
        merged, unmatched, extra = merge_datasets(base, gap)
        self.assertEqual(len(merged), 3)
        self.assertEqual(unmatched["SMILES"].tolist(), ["C"])
        self.assertTrue(extra.empty)

    def test_merge_rejects_duplicate_keys(self):
        base = pd.DataFrame({"SMILES": ["A", "A"]})
        gap = pd.DataFrame(
            {"SMILES": ["A"], "gap": [1.0], "predicted_gap": [1.1]}
        )
        with self.assertRaises(pd.errors.MergeError):
            merge_datasets(base, gap)


if __name__ == "__main__":
    unittest.main()

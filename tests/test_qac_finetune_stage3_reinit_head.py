import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from qac_gap.training.qac_finetune_stage3_reinit_head import (
    BN_STRATEGY,
    EXPECTED_INPUT_HASHES,
    INITIALIZATION,
    LOSS_NAME,
    OPTIMIZER_STEPS,
    PROTOCOL,
    TEST_STATUS,
    checkpoint_validation_errors,
    ensure_final_outputs_are_absent,
    reinitialize_regression_head,
    set_all_batchnorm_eval,
    training_schedule,
    validate_test_gate,
)
from qac_gap.model.gap_gnn import GapPredictionGNN


def make_model() -> GapPredictionGNN:
    return GapPredictionGNN(
        num_node_features=3,
        gat_dims=[4],
        mlp_dims=[4],
        num_edge_features=1,
        num_global_features=1,
        num_heads=1,
        dropout=0.1,
    )


def valid_checkpoint(seed: int, development: np.ndarray, test: np.ndarray) -> dict:
    model = make_model()
    return {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "gat_dims": [4],
            "mlp_dims": [4],
            "num_heads": 1,
            "dropout": 0.1,
        },
        "dataset_info": {
            "num_node_features": 3,
            "num_edge_features": 1,
            "num_global_features": 1,
        },
        "finetune_info": {
            "protocol": PROTOCOL,
            "seed": seed,
            "development_indices": development.tolist(),
            "test_indices": test.tolist(),
            "input_hashes": EXPECTED_INPUT_HASHES,
            "initialization": INITIALIZATION,
            "bn_strategy": BN_STRATEGY,
            "freeze_strategy": "A",
            "optimizer": "AdamW",
            "learning_rate": 3e-4,
            "weight_decay": 1e-4,
            "loss": LOSS_NAME,
            "batch_size": 8,
            "optimizer_steps": OPTIMIZER_STEPS,
            "epochs_including_partial": 77,
            "last_epoch_steps": 12,
            "initial_bias_shift": 0.1,
            "final_bias_shift": -0.1,
            "development_metrics_after_training": {"r2": 0.0, "mae": 1.0, "rmse": 1.0},
            "test_status": TEST_STATUS,
        },
    }


def pretrained_reference() -> dict:
    checkpoint = valid_checkpoint(42, np.arange(100), np.arange(100, 124))
    return {
        "model_config": checkpoint["model_config"],
        "dataset_info": checkpoint["dataset_info"],
    }


def write_valid_history(path: Path) -> None:
    steps = [13] * 76 + [12]
    pd.DataFrame(
        {
            "epoch": range(1, 78),
            "optimizer_steps_this_epoch": steps,
            "optimizer_steps_total": np.cumsum(steps),
            "online_train_mae": np.ones(77),
        }
    ).to_csv(path, index=False)


class Stage3ProtocolTests(unittest.TestCase):
    def test_training_schedule_is_exactly_76_full_epochs_and_one_partial_epoch(self):
        schedule = training_schedule(1000, 13)
        self.assertEqual(schedule[:76], [13] * 76)
        self.assertEqual(schedule[-1], 12)
        self.assertEqual(sum(schedule), 1000)

    def test_all_batchnorm_running_statistics_are_frozen_with_affine_parameters_trainable(self):
        model = make_model()
        model.train()
        set_all_batchnorm_eval(model)
        for module in [*model.gat_bns, *model.mlp_bns]:
            self.assertFalse(module.training)
            self.assertTrue(module.weight.requires_grad)
            self.assertTrue(module.bias.requires_grad)

    def test_head_reset_preserves_gat_and_resets_mlp_batchnorm_state(self):
        torch.manual_seed(7)
        model = make_model()
        gat_weight = model.gat_layers[0].lin.weight.detach().clone()
        with torch.no_grad():
            model.gat_bns[0].running_mean.fill_(3.0)
            model.mlp_bns[0].running_mean.fill_(8.0)
            model.mlp_layers[0].weight.fill_(2.0)
            model.output_layer.weight.fill_(2.0)
        reinitialize_regression_head(model)
        self.assertTrue(torch.equal(model.gat_layers[0].lin.weight, gat_weight))
        self.assertTrue(torch.equal(model.gat_bns[0].running_mean, torch.full((4,), 3.0)))
        self.assertTrue(torch.equal(model.mlp_bns[0].running_mean, torch.zeros(4)))
        self.assertFalse(torch.equal(model.mlp_layers[0].weight, torch.full_like(model.mlp_layers[0].weight, 2.0)))
        self.assertFalse(torch.equal(model.output_layer.weight, torch.full_like(model.output_layer.weight, 2.0)))

    def test_checkpoint_validation_rejects_missing_model_config(self):
        development = np.arange(100)
        test = np.arange(100, 124)
        checkpoint = valid_checkpoint(42, development, test)
        checkpoint.pop("model_config")
        errors = checkpoint_validation_errors(
            checkpoint, 42, development, test, EXPECTED_INPUT_HASHES, pretrained_reference()
        )
        self.assertTrue(any("model_config missing" in error for error in errors))

    def test_existing_final_output_blocks_test_access_before_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            output_dir = directory / "params"
            prediction_dir = directory / "predictions"
            output_dir.mkdir()
            ensure_final_outputs_are_absent(output_dir, prediction_dir)
            (output_dir / "locked_test_metrics_by_seed.csv").write_text("seed\n42\n")
            with self.assertRaisesRegex(RuntimeError, "final output already exists"):
                ensure_final_outputs_are_absent(output_dir, prediction_dir)

    def test_gate_requires_five_strictly_loadable_checkpoints_and_histories(self):
        development = np.arange(100)
        test = np.arange(100, 124)
        seeds = [42, 123, 456, 789, 2024]
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            checkpoints = []
            histories = []
            for seed in seeds:
                checkpoint_path = directory / f"seed_{seed}.pt"
                history_path = directory / f"history_{seed}.csv"
                torch.save(valid_checkpoint(seed, development, test), checkpoint_path)
                write_valid_history(history_path)
                checkpoints.append(checkpoint_path)
                histories.append(history_path)
            loaded = validate_test_gate(
                checkpoints,
                histories,
                seeds,
                development,
                test,
                EXPECTED_INPUT_HASHES,
                pretrained_reference(),
            )
        self.assertEqual(len(loaded), 5)


if __name__ == "__main__":
    unittest.main()

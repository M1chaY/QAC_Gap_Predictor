"""Standalone validation entry point for the QAC-only comparison model."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from qac_gap.dataset.splitter import set_seed
from qac_gap.model.gap_gnn import GapPredictionGNN
from qac_gap.training.qac_only_baseline import (
    BATCH_SIZE,
    BN_STRATEGY,
    EXPECTED_INPUT_HASHES,
    INITIALIZATION,
    LEARNING_RATE,
    LOSS_NAME,
    OPTIMIZER_STEPS,
    PROTOCOL,
    TEST_STATUS,
    WEIGHT_DECAY,
    checkpoint_validation_errors,
    create_random_model,
    ensure_final_outputs_are_absent,
    expected_schedule,
    history_validation_errors,
)


def reference_checkpoint() -> dict:
    model = GapPredictionGNN(
        num_node_features=3,
        gat_dims=[4],
        mlp_dims=[4],
        num_edge_features=1,
        num_global_features=1,
        num_heads=1,
        dropout=0.1,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(123.0)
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
    }


def valid_checkpoint(seed: int, development: np.ndarray, test: np.ndarray) -> dict:
    reference = reference_checkpoint()
    set_seed(seed)
    model = create_random_model(reference, torch.device("cpu"))
    schedule = expected_schedule(len(development))
    return {
        "model_state_dict": model.state_dict(),
        "model_config": reference["model_config"],
        "dataset_info": reference["dataset_info"],
        "baseline_info": {
            "protocol": PROTOCOL,
            "seed": seed,
            "development_indices": development.tolist(),
            "test_indices": test.tolist(),
            "input_hashes": EXPECTED_INPUT_HASHES,
            "initialization": INITIALIZATION,
            "bn_strategy": BN_STRATEGY,
            "trainable_scope": "full_model",
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "loss": LOSS_NAME,
            "batch_size": BATCH_SIZE,
            "optimizer_steps": OPTIMIZER_STEPS,
            "epochs_including_partial": len(schedule),
            "last_epoch_steps": schedule[-1],
            "initial_bias_shift": 0.1,
            "final_bias_shift": -0.1,
            "development_metrics_after_training": {"r2": 0.0, "mae": 1.0, "rmse": 1.0},
            "test_status": TEST_STATUS,
        },
    }


class QacOnlyBaselineValidation:
    def validate_random_model_uses_schema_but_not_reference_parameters(self):
        reference = reference_checkpoint()
        set_seed(42)
        model = create_random_model(reference, torch.device("cpu"))
        first_parameter = next(model.parameters()).detach()
        if torch.all(first_parameter == 123.0):
            raise RuntimeError("Random model copied parameters from the reference")

    def validate_schedule_matches_formal_transfer_protocol(self):
        schedule = expected_schedule()
        if schedule != [13] * 76 + [12] or sum(schedule) != 1000:
            raise RuntimeError(f"Unexpected optimizer-step schedule: {schedule}")

    def validate_checkpoint_gate_requires_random_initialization_metadata(self):
        development = np.arange(100)
        test = np.arange(100, 124)
        checkpoint = valid_checkpoint(42, development, test)
        errors = checkpoint_validation_errors(
            checkpoint,
            42,
            development,
            test,
            EXPECTED_INPUT_HASHES,
            reference_checkpoint(),
        )
        if errors:
            raise RuntimeError("Valid random-initialization metadata was rejected: " + "; ".join(errors))
        checkpoint["baseline_info"]["initialization"] = {"source": "pretrained"}
        errors = checkpoint_validation_errors(
            checkpoint,
            42,
            development,
            test,
            EXPECTED_INPUT_HASHES,
            reference_checkpoint(),
        )
        if not any("initialization" in error for error in errors):
            raise RuntimeError("Pretrained initialization metadata was not rejected")

    def validate_history_and_final_output_guards(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            schedule = expected_schedule()
            history_path = directory / "history.csv"
            pd.DataFrame(
                {
                    "epoch": range(1, len(schedule) + 1),
                    "optimizer_steps_this_epoch": schedule,
                    "optimizer_steps_total": np.cumsum(schedule),
                    "online_train_mae": np.ones(len(schedule)),
                }
            ).to_csv(history_path, index=False)
            errors = history_validation_errors(history_path)
            if errors:
                raise RuntimeError("Valid training history was rejected: " + "; ".join(errors))
            ensure_final_outputs_are_absent(directory)
            (directory / "baseline_summary.json").write_text("{}", encoding="utf-8")
            try:
                ensure_final_outputs_are_absent(directory)
            except RuntimeError as error:
                if "final output already exists" not in str(error):
                    raise
            else:
                raise RuntimeError("Existing final output did not close the Test gate")

    def run(self) -> None:
        self.validate_random_model_uses_schema_but_not_reference_parameters()
        self.validate_schedule_matches_formal_transfer_protocol()
        self.validate_checkpoint_gate_requires_random_initialization_metadata()
        self.validate_history_and_final_output_guards()


if __name__ == "__main__":
    QacOnlyBaselineValidation().run()
    print("QAC-only comparison-model validation passed")

"""Five-seed QAC-only baseline with random model initialization.

The protocol matches the formal QAC transfer run except that no pretrained
parameter is loaded. The hash-verified QM9 checkpoint is read only for the
model schema and feature dimensions. The fixed Test loader is constructed only
after all five training-only checkpoints pass the protocol gate.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from qac_gap.dataset.joblib_loader import PreparedGraphDataset
from qac_gap.dataset.splitter import set_seed
from qac_gap.io.serialization import file_sha256, write_json
from qac_gap.model.checkpoints import create_model_from_checkpoint, load_checkpoint
from qac_gap.model.gap_gnn import GapPredictionGNN
from qac_gap.model.training import evaluate
from qac_gap.paths import CONFIG_DIR, PROJECT_ROOT
from qac_gap.training.qac_finetune import (
    calibrate_output_bias,
    make_all_parameters_trainable,
    metrics_dict,
    train_fixed_optimizer_steps,
    training_schedule,
)
from qac_gap.training.qac_finetune_protocol import (
    metric_summary,
    resolve_fixed_test_indices,
)


CONFIG_PATH = CONFIG_DIR / "qac_only_baseline.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _path(section: str, key: str) -> Path:
    return PROJECT_ROOT / CONFIG[section][key]


DATASET_PATH = _path("inputs", "dataset")
ARCHITECTURE_REFERENCE_PATH = _path("inputs", "architecture_reference")
MANIFEST_PATH = _path("inputs", "manifest")
TRANSFER_SUMMARY_PATH = _path("inputs", "transfer_summary")
OUTPUT_DIR = _path("outputs", "training")
CHECKPOINT_DIR = _path("outputs", "checkpoints")

PROTOCOL = CONFIG["protocol"]
TEST_STATUS = CONFIG["test_status"]
TRAINING_SEEDS = list(CONFIG["training_seeds"])
OPTIMIZER_STEPS = int(CONFIG["optimizer_steps"])
BATCH_SIZE = int(CONFIG["batch_size"])
LEARNING_RATE = float(CONFIG["learning_rate"])
WEIGHT_DECAY = float(CONFIG["weight_decay"])
LOSS_NAME = CONFIG["loss_name"]
BN_STRATEGY = CONFIG["bn_strategy"]
INITIALIZATION = dict(CONFIG["initialization"])
EXPECTED_INPUT_HASHES = dict(CONFIG["expected_input_hashes"])
TEST_RECORD_NAME = "test_evaluation_record.json"


def input_hashes(args: argparse.Namespace) -> dict[str, str]:
    return {
        "dataset_sha256": file_sha256(args.dataset),
        "architecture_reference_sha256": file_sha256(args.architecture_reference),
        "fixed_test_manifest_sha256": file_sha256(args.manifest),
    }


def dataset_info(dataset: PreparedGraphDataset) -> dict[str, int]:
    return {
        "num_node_features": dataset.num_node_features,
        "num_edge_features": dataset.num_edge_features,
        "num_global_features": dataset.num_global_features,
    }


def load_and_validate_inputs(
    args: argparse.Namespace,
) -> tuple[dict[str, str], PreparedGraphDataset, np.ndarray, np.ndarray, pd.DataFrame, dict]:
    hashes = input_hashes(args)
    mismatches = [
        f"{name}: expected {EXPECTED_INPUT_HASHES[name]}, got {actual}"
        for name, actual in hashes.items()
        if actual != EXPECTED_INPUT_HASHES[name]
    ]
    if mismatches:
        raise RuntimeError("QAC-only input hash mismatch:\n" + "\n".join(mismatches))
    if INITIALIZATION.get("pretrained_parameters_loaded") is not False:
        raise RuntimeError("QAC-only configuration must prohibit pretrained parameter loading")

    dataset = PreparedGraphDataset(args.dataset)
    test_indices, manifest = resolve_fixed_test_indices(dataset, args.manifest)
    test_set = set(test_indices.tolist())
    development_indices = np.asarray(
        [index for index in range(len(dataset)) if index not in test_set], dtype=int
    )
    if len(development_indices) != 100 or len(test_indices) != 24:
        raise RuntimeError("QAC-only requires exactly 100 development and 24 fixed Test samples")
    if set(development_indices) & test_set:
        raise RuntimeError("Development and fixed Test indices overlap")

    reference = load_checkpoint(args.architecture_reference, torch.device("cpu"))
    for key in ("model_config", "dataset_info"):
        if key not in reference:
            raise RuntimeError(f"Architecture reference is missing {key}")
    expected_dimensions = {
        name: int(reference["dataset_info"][name])
        for name in ("num_node_features", "num_edge_features", "num_global_features")
    }
    if dataset_info(dataset) != expected_dimensions:
        raise RuntimeError(
            f"QAC feature dimensions {dataset_info(dataset)} do not match "
            f"the architecture reference {expected_dimensions}"
        )
    return hashes, dataset, development_indices, test_indices, manifest, reference


def create_random_model(reference: dict, device: torch.device) -> GapPredictionGNN:
    config = reference["model_config"]
    info = reference["dataset_info"]
    return GapPredictionGNN(
        num_node_features=info["num_node_features"],
        gat_dims=config["gat_dims"],
        mlp_dims=config["mlp_dims"],
        num_edge_features=info.get("num_edge_features", 1),
        num_global_features=info["num_global_features"],
        num_heads=config["num_heads"],
        dropout=config["dropout"],
    ).to(device)


def checkpoint_path_for(directory: Path, seed: int) -> Path:
    return directory / f"qac_only_seed_{seed}.pt"


def history_path_for(directory: Path, seed: int) -> Path:
    return directory / f"training_history_seed_{seed}.csv"


def expected_schedule(development_count: int = 100) -> list[int]:
    batches_per_epoch = math.ceil(development_count / BATCH_SIZE)
    return training_schedule(OPTIMIZER_STEPS, batches_per_epoch)


def history_validation_errors(path: Path) -> list[str]:
    if not path.exists():
        return [f"training history missing: {path}"]
    history = pd.read_csv(path)
    required = {
        "epoch",
        "optimizer_steps_this_epoch",
        "optimizer_steps_total",
        "online_train_mae",
    }
    missing = required - set(history.columns)
    if missing:
        return [f"training history missing columns: {sorted(missing)}"]
    schedule = np.asarray(expected_schedule(), dtype=int)
    try:
        epochs = history["epoch"].to_numpy(dtype=int)
        steps = history["optimizer_steps_this_epoch"].to_numpy(dtype=int)
        totals = history["optimizer_steps_total"].to_numpy(dtype=int)
    except (TypeError, ValueError):
        return ["training history has non-integer schedule values"]
    errors = []
    if not np.array_equal(epochs, np.arange(1, len(schedule) + 1)):
        errors.append("training history epoch sequence is invalid")
    if not np.array_equal(steps, schedule):
        errors.append("training history optimizer-step schedule is invalid")
    if not np.array_equal(totals, np.cumsum(schedule)):
        errors.append("training history cumulative optimizer steps are invalid")
    return errors


def checkpoint_validation_errors(
    checkpoint: dict,
    seed: int,
    development_indices: np.ndarray,
    test_indices: np.ndarray,
    hashes: dict[str, str],
    reference: dict,
) -> list[str]:
    schedule = expected_schedule(len(development_indices))
    info = checkpoint.get("baseline_info", {})
    expected = {
        "protocol": PROTOCOL,
        "seed": seed,
        "development_indices": development_indices.tolist(),
        "test_indices": test_indices.tolist(),
        "input_hashes": hashes,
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
        "test_status": TEST_STATUS,
    }
    errors = [
        f"{key}: expected {value!r}, got {info.get(key)!r}"
        for key, value in expected.items()
        if info.get(key) != value
    ]
    for key in ("model_state_dict", "model_config", "dataset_info"):
        if key not in checkpoint:
            errors.append(f"{key} missing")
    if checkpoint.get("model_config") != reference.get("model_config"):
        errors.append("model_config differs from the architecture reference")
    if checkpoint.get("dataset_info") != reference.get("dataset_info"):
        errors.append("dataset_info differs from the architecture reference")
    for key in ("initial_bias_shift", "final_bias_shift", "development_metrics_after_training"):
        if key not in info:
            errors.append(f"{key} missing")
    return errors


def train_one_seed(
    seed: int,
    hashes: dict[str, str],
    dataset: PreparedGraphDataset,
    development_indices: np.ndarray,
    test_indices: np.ndarray,
    reference: dict,
    device: torch.device,
    output_dir: Path,
    checkpoint_dir: Path,
) -> Path:
    checkpoint_path = checkpoint_path_for(checkpoint_dir, seed)
    history_path = history_path_for(output_dir, seed)
    if checkpoint_path.exists() or history_path.exists():
        raise FileExistsError(f"Refusing to overwrite seed {seed} QAC-only training output")

    set_seed(seed)
    development_graphs = [dataset[int(index)] for index in development_indices]
    evaluation_loader = DataLoader(development_graphs, batch_size=32, shuffle=False)
    model = create_random_model(reference, device)
    initial_bias_shift = calibrate_output_bias(model, evaluation_loader, device)
    trainable = make_all_parameters_trainable(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history = train_fixed_optimizer_steps(
        model,
        development_graphs,
        optimizer,
        device,
        BATCH_SIZE,
        OPTIMIZER_STEPS,
    )
    final_bias_shift = calibrate_output_bias(model, evaluation_loader, device)
    development_metrics = metrics_dict(evaluate(model, evaluation_loader, device))
    baseline_info = {
        "protocol": PROTOCOL,
        "seed": seed,
        "development_indices": development_indices.tolist(),
        "test_indices": test_indices.tolist(),
        "input_hashes": hashes,
        "initialization": INITIALIZATION,
        "bn_strategy": BN_STRATEGY,
        "trainable_scope": "full_model",
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "loss": LOSS_NAME,
        "batch_size": BATCH_SIZE,
        "optimizer_steps": OPTIMIZER_STEPS,
        "epochs_including_partial": len(history),
        "last_epoch_steps": int(history[-1]["optimizer_steps_this_epoch"]),
        "initial_bias_shift": initial_bias_shift,
        "final_bias_shift": final_bias_shift,
        "trainable_parameters": trainable,
        "development_metrics_after_training": development_metrics,
        "test_status": TEST_STATUS,
    }
    pd.DataFrame(history).to_csv(history_path, index=False)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": reference["model_config"],
            "dataset_info": reference["dataset_info"],
            "baseline_info": baseline_info,
        },
        checkpoint_path,
    )
    print(
        f"seed={seed}: steps={OPTIMIZER_STEPS}, "
        f"development MAE={development_metrics['mae']:.6f}, saved={checkpoint_path.name}"
    )
    return checkpoint_path


def validate_test_gate(
    checkpoint_paths: list[Path],
    history_paths: list[Path],
    development_indices: np.ndarray,
    test_indices: np.ndarray,
    hashes: dict[str, str],
    reference: dict,
) -> None:
    failures = []
    if len(checkpoint_paths) != 5 or len(set(checkpoint_paths)) != 5:
        failures.append("five distinct checkpoints are required")
    for path, history_path, seed in zip(checkpoint_paths, history_paths, TRAINING_SEEDS):
        if not path.exists():
            failures.append(f"seed {seed}: checkpoint missing")
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        errors = checkpoint_validation_errors(
            checkpoint, seed, development_indices, test_indices, hashes, reference
        )
        errors.extend(history_validation_errors(history_path))
        if not errors:
            try:
                create_model_from_checkpoint(checkpoint, torch.device("cpu"))
            except (KeyError, RuntimeError, TypeError) as error:
                errors.append(f"strict checkpoint load failed: {error}")
        if errors:
            failures.append(f"seed {seed}: " + "; ".join(errors))
    if failures:
        raise RuntimeError("QAC-only Test gate remains locked:\n" + "\n".join(failures))


def ensure_final_outputs_are_absent(output_dir: Path) -> None:
    protected = [
        output_dir / TEST_RECORD_NAME,
        output_dir / "test_gate_record.json",
        output_dir / "locked_test_metrics_by_seed.csv",
        output_dir / "baseline_summary.json",
        output_dir / "baseline_report.md",
        *[
            output_dir / f"locked_test_predictions_seed_{seed}.csv"
            for seed in TRAINING_SEEDS
        ],
    ]
    existing = [str(path) for path in protected if path.exists()]
    if existing:
        raise RuntimeError(
            "QAC-only final output already exists; refusing Test access or overwrite:\n"
            + "\n".join(existing)
        )


def evaluate_locked_test_once(
    checkpoint_paths: list[Path],
    dataset: PreparedGraphDataset,
    test_indices: np.ndarray,
    manifest: pd.DataFrame,
    device: torch.device,
    output_dir: Path,
    gate_record: dict,
) -> list[dict]:
    record_path = output_dir / TEST_RECORD_NAME
    write_json(
        record_path,
        {
            "status": "TEST_EVALUATION_STARTED",
            "protocol": PROTOCOL,
            "seeds": TRAINING_SEEDS,
            "checkpoint_sha256": gate_record["checkpoint_sha256"],
        },
    )
    loader = DataLoader(
        [dataset[int(index)] for index in test_indices], batch_size=24, shuffle=False
    )
    results = []
    try:
        for checkpoint_path, seed in zip(checkpoint_paths, TRAINING_SEEDS):
            checkpoint = load_checkpoint(checkpoint_path, device)
            model = create_model_from_checkpoint(checkpoint, device)
            values = evaluate(model, loader, device)
            table = manifest.copy()
            table["dataset_index"] = test_indices
            table["target_gap"] = values[4]
            table["predicted_gap"] = values[3]
            table["residual_target_minus_prediction"] = values[4] - values[3]
            if len(table) != 24 or table["SMILES"].tolist() != manifest["SMILES"].tolist():
                raise RuntimeError("Fixed Test prediction order differs from the manifest")
            table.to_csv(
                output_dir / f"locked_test_predictions_seed_{seed}.csv", index=False
            )
            results.append(
                {
                    "seed": seed,
                    "test_r2": float(values[0]),
                    "test_mae": float(values[1]),
                    "test_rmse": float(values[2]),
                    "model_path": str(checkpoint_path.relative_to(PROJECT_ROOT)),
                }
            )
            del model
    except Exception:
        write_json(
            record_path,
            {
                "status": "TEST_EVALUATION_INTERRUPTED_DO_NOT_RERUN_AUTOMATICALLY",
                "protocol": PROTOCOL,
                "seeds": TRAINING_SEEDS,
            },
        )
        raise
    pd.DataFrame(results).to_csv(
        output_dir / "locked_test_metrics_by_seed.csv", index=False
    )
    write_json(
        record_path,
        {
            "status": "TEST_EVALUATION_COMPLETED_ONCE",
            "protocol": PROTOCOL,
            "seeds": TRAINING_SEEDS,
            "metrics_path": str(
                (output_dir / "locked_test_metrics_by_seed.csv").relative_to(PROJECT_ROOT)
            ),
        },
    )
    return results


def comparison_with_transfer(summary: dict, path: Path) -> dict | None:
    if not path.exists():
        return None
    transfer = json.loads(path.read_text(encoding="utf-8"))["test_metrics"]
    return {
        "transfer_summary_path": str(path.relative_to(PROJECT_ROOT)),
        "transfer_test_metrics": transfer,
        "qac_only_minus_transfer_mean": {
            metric: summary[metric]["mean"] - transfer[metric]["mean"]
            for metric in ("test_r2", "test_mae", "test_rmse")
        },
    }


def write_report(
    path: Path, results: list[dict], summary: dict, comparison: dict | None
) -> None:
    lines = [
        "# QAC-only random-initialization baseline",
        "",
        f"- Protocol: {PROTOCOL}",
        f"- Seeds: {TRAINING_SEEDS}",
        "- Data: the same 100 development molecules and fixed 24-molecule Test set.",
        "- Training: the same architecture, full-model optimization, batch size 8,",
        "  AdamW settings, MAE loss, fixed BatchNorm statistics, and exactly 1000 steps.",
        "- Only intended difference: all model parameters start from random initialization;",
        "  the QM9 checkpoint supplies architecture metadata only and no parameter values.",
        "- Reported SD is the five-seed sample standard deviation (ddof=1).",
        "",
        "## Fixed-Test metrics",
        "",
        "| metric | mean +/- SD | min | max |",
        "| --- | ---: | ---: | ---: |",
    ]
    for metric, label in (
        ("test_r2", "R2"),
        ("test_mae", "MAE (eV)"),
        ("test_rmse", "RMSE (eV)"),
    ):
        item = summary[metric]
        lines.append(
            f"| {label} | {item['mean']:.6f} +/- {item['sd']:.6f} | "
            f"{item['min']:.6f} | {item['max']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Per-seed metrics",
            "",
            "| seed | R2 | MAE (eV) | RMSE (eV) |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for row in results:
        lines.append(
            f"| {row['seed']} | {row['test_r2']:.6f} | "
            f"{row['test_mae']:.6f} | {row['test_rmse']:.6f} |"
        )
    if comparison:
        transfer = comparison["transfer_test_metrics"]
        delta = comparison["qac_only_minus_transfer_mean"]
        lines.extend(
            [
                "",
                "## Comparison with the formal pretrained-transfer run",
                "",
                "| metric | QAC-only mean | transfer mean | QAC-only minus transfer |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for metric, label in (
            ("test_r2", "R2"),
            ("test_mae", "MAE (eV)"),
            ("test_rmse", "RMSE (eV)"),
        ):
            lines.append(
                f"| {label} | {summary[metric]['mean']:.6f} | "
                f"{transfer[metric]['mean']:.6f} | {delta[metric]:+.6f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=TRAINING_SEEDS)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument(
        "--architecture-reference", type=Path, default=ARCHITECTURE_REFERENCE_PATH
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--transfer-summary", type=Path, default=TRANSFER_SUMMARY_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.seeds != TRAINING_SEEDS:
        raise RuntimeError(f"QAC-only requires exactly these ordered seeds: {TRAINING_SEEDS}")
    hashes, dataset, development, test, manifest, reference = load_and_validate_inputs(args)
    if args.preflight:
        print(
            f"QAC-only preflight passed: hashes verified; development={len(development)}; "
            f"fixed Test={len(test)}; architecture={reference['model_config']}"
        )
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ensure_final_outputs_are_absent(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; pretrained parameters loaded: False")
    checkpoint_paths = []
    history_paths = []
    for position, seed in enumerate(TRAINING_SEEDS, start=1):
        checkpoint_path = checkpoint_path_for(args.checkpoint_dir, seed)
        history_path = history_path_for(args.output_dir, seed)
        if checkpoint_path.exists() or history_path.exists():
            if not args.skip_existing or not checkpoint_path.exists() or not history_path.exists():
                raise FileExistsError(f"seed {seed}: incomplete or non-reusable output exists")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            errors = checkpoint_validation_errors(
                checkpoint, seed, development, test, hashes, reference
            )
            errors.extend(history_validation_errors(history_path))
            if errors:
                raise RuntimeError(f"seed {seed}: invalid existing output: {'; '.join(errors)}")
            print(f"[{position}/5] Reusing verified QAC-only seed={seed}")
        else:
            print(f"[{position}/5] Training QAC-only seed={seed}; Test loader unavailable")
            train_one_seed(
                seed,
                hashes,
                dataset,
                development,
                test,
                reference,
                device,
                args.output_dir,
                args.checkpoint_dir,
            )
        checkpoint_paths.append(checkpoint_path)
        history_paths.append(history_path)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    validate_test_gate(
        checkpoint_paths, history_paths, development, test, hashes, reference
    )
    gate_record = {
        "status": "OPEN_AFTER_FIVE_QAC_ONLY_CHECKPOINTS_VALIDATED",
        "protocol": PROTOCOL,
        "seeds": TRAINING_SEEDS,
        "input_hashes": hashes,
        "development_indices": development.tolist(),
        "test_indices": test.tolist(),
        "checkpoint_sha256": {
            str(seed): file_sha256(path)
            for seed, path in zip(TRAINING_SEEDS, checkpoint_paths)
        },
        "history_sha256": {
            str(seed): file_sha256(path)
            for seed, path in zip(TRAINING_SEEDS, history_paths)
        },
    }
    write_json(args.output_dir / "test_gate_record.json", gate_record)
    print("Five checkpoints passed the gate. Evaluating the fixed Test once.")
    results = evaluate_locked_test_once(
        checkpoint_paths, dataset, test, manifest, device, args.output_dir, gate_record
    )
    summary = metric_summary(results)
    comparison = comparison_with_transfer(summary, args.transfer_summary)
    write_json(
        args.output_dir / "baseline_summary.json",
        {
            "protocol": PROTOCOL,
            "input_hashes": hashes,
            "test_gate": gate_record,
            "test_metrics": summary,
            "comparison_with_transfer": comparison,
            "test_interpretation": "fixed_protocol_baseline_evaluation",
        },
    )
    write_report(args.output_dir / "baseline_report.md", results, summary, comparison)
    print(f"Report: {args.output_dir / 'baseline_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

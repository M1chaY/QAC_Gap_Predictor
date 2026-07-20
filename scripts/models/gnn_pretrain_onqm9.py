"""使用 Optuna 最终配置在 QM9 数据集上训练预训练模型。

该入口只接受已经完成搜索和最终评估的配置。训练、验证和测试划分与
Optuna 搜索保持一致，并把数据哈希、实际划分索引和运行环境写入检查点，
便于返修阶段复核结果来源。
"""

import argparse
import copy
import csv
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch_geometric
from torch_geometric.loader import DataLoader

from src import PreparedGraphDataset, GapPredictionGNN, evaluate, set_seed, train_epoch


warnings.filterwarnings("ignore", message=".*torch-scatter.*")

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
PARAMS_DIR = MODEL_DIR / "params"
RANDOM_SEED = 42


def load_config(config_path: Path) -> dict:
    """读取 Optuna 最佳配置。"""
    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """流式计算文件 SHA-256，避免把大型 joblib 一次读入内存。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_pretrain_config(config: dict, dataset_path: Path, dataset) -> str:
    """验证配置确为最终结果，且与即将训练的数据集完全一致。

    Returns:
        当前数据集文件的 SHA-256。
    """
    search_info = config.get("search_info", {})
    performance = config.get("best_performance", {})
    dataset_info = config.get("dataset_info", {})

    if not search_info.get("completed_at"):
        raise ValueError(
            "Optuna config is an intermediate snapshot: search_info.completed_at "
            "is missing. Wait for the search to finish before pretraining."
        )

    missing_metrics = [
        name
        for name in ("val_mae", "test_r2", "test_mae", "test_rmse")
        if performance.get(name) is None
    ]
    if missing_metrics:
        raise ValueError(
            "Optuna config has no final evaluation for: " + ", ".join(missing_metrics)
        )
    if not config.get("best_params"):
        raise ValueError("Optuna config does not contain best_params.")

    recorded_hashes = {
        value
        for value in (
            search_info.get("dataset_sha256"),
            dataset_info.get("dataset_sha256"),
        )
        if value
    }
    if not recorded_hashes:
        raise ValueError("Optuna config does not record dataset_sha256.")
    if len(recorded_hashes) != 1:
        raise ValueError("Optuna config contains inconsistent dataset hashes.")

    actual_hash = compute_sha256(dataset_path)
    expected_hash = next(iter(recorded_hashes))
    if actual_hash != expected_hash:
        raise ValueError(
            "Dataset hash mismatch: Optuna searched a different joblib file "
            f"(expected {expected_hash}, got {actual_hash})."
        )

    actual_info = {
        "total_samples": len(dataset),
        "num_node_features": dataset.num_node_features,
        "num_edge_features": dataset.num_edge_features,
        "num_global_features": dataset.num_global_features,
    }
    mismatches = []
    for key, actual_value in actual_info.items():
        expected_value = dataset_info.get(key)
        if expected_value is None:
            mismatches.append(f"{key}=missing (actual {actual_value})")
        elif int(expected_value) != int(actual_value):
            mismatches.append(f"{key}={expected_value} (actual {actual_value})")
    if mismatches:
        raise ValueError("Dataset metadata mismatch: " + "; ".join(mismatches))

    return actual_hash


def validate_legacy_parameter_config(config: dict, dataset) -> None:
    """Validate only the model compatibility of a historical parameter set.

    Historical Optuna results may refer to a superseded dataset and therefore
    must not pass the strict provenance checks used by the official workflow.
    The legacy demo deliberately reuses only ``best_params`` on the current
    dataset so that the comparison isolates hyperparameters.
    """
    if not config.get("best_params"):
        raise ValueError("Historical config does not contain best_params.")

    dataset_info = config.get("dataset_info", {})
    feature_mismatches = []
    for key, actual_value in (
        ("num_node_features", dataset.num_node_features),
        ("num_edge_features", dataset.num_edge_features),
        ("num_global_features", dataset.num_global_features),
    ):
        expected_value = dataset_info.get(key)
        if expected_value is not None and int(expected_value) != int(actual_value):
            feature_mismatches.append(
                f"{key}={expected_value} (current dataset {actual_value})"
            )
    if feature_mismatches:
        raise ValueError(
            "Historical model feature dimensions are incompatible: "
            + "; ".join(feature_mismatches)
        )


def build_split_indices(
    total_size: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """复现搜索脚本的 ``RandomState(seed).permutation`` 划分。"""
    indices = np.random.RandomState(seed).permutation(total_size)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    return (
        indices[:train_size],
        indices[train_size : train_size + val_size],
        indices[train_size + val_size :],
    )


def make_train_loader(data: list, batch_size: int, seed: int) -> DataLoader:
    """为训练 DataLoader 使用独立生成器，避免顺序受其他随机操作影响。"""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(data, batch_size=batch_size, shuffle=True, generator=generator)


def _state_to_cpu(value):
    """递归复制状态字典并把张量移到 CPU。"""
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _state_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_state_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_state_to_cpu(item) for item in value)
    return copy.deepcopy(value)


def _evaluate_snapshot(model, loaders: dict, device) -> tuple[dict, dict]:
    """Evaluate one model snapshot on train, validation, and test splits."""
    metrics = {}
    predictions = {}
    for split_name, loader in loaders.items():
        r2, mae, rmse, split_predictions, split_targets = evaluate(
            model, loader, device
        )
        metrics[split_name] = {
            "r2": float(r2),
            "mae": float(mae),
            "rmse": float(rmse),
        }
        predictions[split_name] = (
            np.asarray(split_predictions, dtype=float),
            np.asarray(split_targets, dtype=float),
        )
    return metrics, predictions


def _print_snapshot_metrics(title: str, metrics: dict) -> None:
    print("\n" + title)
    print("-" * len(title))
    for split_name in ("train", "val", "test"):
        values = metrics[split_name]
        print(
            f"  {split_name.upper():5s} | "
            f"R2={values['r2']:.6f} | "
            f"MAE={values['mae']:.6f} | "
            f"RMSE={values['rmse']:.6f}"
        )


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")


def pretrain_on_qm9(
    dataset_path: Path,
    config: dict,
    num_epochs: int = 1000,
    patience: int = 50,
    batch_size: int = 64,
    *,
    run_name: str = "current_optuna",
    run_role: str = "official",
    config_path: Path | None = None,
    model_path: Path | None = None,
    artifact_dir: Path | None = None,
    strict_config: bool = True,
    log_every: int = 10,
) -> bool:
    """Train one QM9 model and persist auditable process/result artifacts."""
    try:
        set_seed(RANDOM_SEED)

        print("\n" + "=" * 60)
        print("Loading and validating dataset/config")
        print("=" * 60)
        dataset = PreparedGraphDataset(dataset_path)
        if strict_config:
            dataset_hash = validate_pretrain_config(config, dataset_path, dataset)
            config_policy = "strict_current_dataset_provenance"
        else:
            validate_legacy_parameter_config(config, dataset)
            dataset_hash = compute_sha256(dataset_path)
            config_policy = "legacy_hyperparameters_retrained_on_current_dataset"

        train_indices, val_indices, test_indices = build_split_indices(len(dataset))
        train_data = [dataset[int(index)] for index in train_indices]
        val_data = [dataset[int(index)] for index in val_indices]
        test_data = [dataset[int(index)] for index in test_indices]

        config_path = Path(config_path).resolve() if config_path else None
        artifact_dir = Path(artifact_dir or PARAMS_DIR).resolve()
        model_path = Path(model_path or (MODEL_DIR / "qm9_pretrained.pt")).resolve()
        artifact_dir.mkdir(exist_ok=True, parents=True)
        model_path.parent.mkdir(exist_ok=True, parents=True)

        if run_role == "official":
            history_npz_path = artifact_dir / "qm9_pretrain_history.npz"
            history_csv_path = artifact_dir / "qm9_pretrain_history.csv"
            progress_json_path = artifact_dir / "qm9_pretrain_progress.json"
            metrics_json_path = artifact_dir / "qm9_pretrain_metrics.json"
            metrics_csv_path = artifact_dir / "qm9_pretrain_snapshot_metrics.csv"
            predictions_csv_path = artifact_dir / "qm9_pretrain_predictions.csv"
        else:
            history_npz_path = artifact_dir / "training_history.npz"
            history_csv_path = artifact_dir / "training_history.csv"
            progress_json_path = artifact_dir / "progress.json"
            metrics_json_path = artifact_dir / "metrics.json"
            metrics_csv_path = artifact_dir / "snapshot_metrics.csv"
            predictions_csv_path = artifact_dir / "predictions.csv"

        print(f"  Samples: {len(dataset)}")
        print(f"  Features: node={dataset.num_node_features}, "
              f"edge={dataset.num_edge_features}, global={dataset.num_global_features}")
        print(f"  SHA-256: {dataset_hash}")
        print(f"  Split: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")
        print(f"  Run: {run_name} ({run_role})")
        print(f"  Config policy: {config_policy}")
        if config_path:
            print(f"  Config source: {config_path}")

        train_loader = make_train_loader(train_data, batch_size, RANDOM_SEED)
        train_eval_loader = DataLoader(
            train_data, batch_size=batch_size, shuffle=False
        )
        val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
        evaluation_loaders = {
            "train": train_eval_loader,
            "val": val_loader,
            "test": test_loader,
        }

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        best_params = config["best_params"]
        model = GapPredictionGNN(
            num_node_features=dataset.num_node_features,
            gat_dims=best_params["gat_dims"],
            mlp_dims=best_params["mlp_dims"],
            num_edge_features=dataset.num_edge_features,
            num_global_features=dataset.num_global_features,
            num_heads=best_params["num_heads"],
            dropout=best_params["dropout"],
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=best_params["lr"],
            weight_decay=best_params["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-6
        )

        print("\n" + "=" * 60)
        print("Training")
        print("=" * 60)
        print(f"Device: {device}; model parameters: {model.count_parameters():,}")
        print(
            "Per-epoch Train is online training MAE; Val is evaluated after the "
            "epoch. Test is evaluated only after training."
        )

        train_losses = []
        val_losses = []
        val_r2_values = []
        val_rmse_values = []
        learning_rates = []
        epoch_seconds = []
        history_rows = []
        best_val_mae = float("inf")
        best_epoch = 0
        patience_counter = 0
        best_state = None
        best_optimizer_state = None
        best_scheduler_state = None
        cumulative_seconds = 0.0
        termination_reason = "max_epochs"
        _write_json(
            progress_json_path,
            {
                "status": "running",
                "run_name": run_name,
                "run_role": run_role,
                "started_at": datetime.now().astimezone().isoformat(),
                "current_epoch": 0,
                "max_epochs": num_epochs,
                "best_epoch": None,
                "best_val_mae": None,
            },
        )

        for epoch in range(1, num_epochs + 1):
            epoch_started = time.perf_counter()
            train_loss = train_epoch(model, train_loader, optimizer, device)
            val_r2, val_mae, val_rmse, _, _ = evaluate(model, val_loader, device)
            train_losses.append(train_loss)
            val_losses.append(val_mae)
            val_r2_values.append(val_r2)
            val_rmse_values.append(val_rmse)
            scheduler.step(val_mae)
            current_lr = optimizer.param_groups[0]["lr"]
            learning_rates.append(current_lr)

            is_best = val_mae < best_val_mae
            if val_mae < best_val_mae:
                best_val_mae = float(val_mae)
                best_epoch = epoch
                patience_counter = 0
                best_state = _state_to_cpu(model.state_dict())
                # 权重、优化器和调度器必须来自同一个最佳 epoch。
                best_optimizer_state = _state_to_cpu(optimizer.state_dict())
                best_scheduler_state = _state_to_cpu(scheduler.state_dict())
            else:
                patience_counter += 1

            elapsed = time.perf_counter() - epoch_started
            cumulative_seconds += elapsed
            epoch_seconds.append(elapsed)
            history_row = {
                "epoch": epoch,
                "train_online_mae": float(train_loss),
                "val_r2": float(val_r2),
                "val_mae": float(val_mae),
                "val_rmse": float(val_rmse),
                "learning_rate": float(current_lr),
                "epoch_seconds": float(elapsed),
                "cumulative_seconds": float(cumulative_seconds),
                "is_new_best": int(is_best),
                "best_epoch_so_far": best_epoch,
                "best_val_mae_so_far": float(best_val_mae),
                "patience_counter": patience_counter,
            }
            history_rows.append(history_row)
            _write_csv(history_csv_path, history_rows, list(history_row))
            _write_json(
                progress_json_path,
                {
                    "status": "running",
                    "run_name": run_name,
                    "run_role": run_role,
                    "updated_at": datetime.now().astimezone().isoformat(),
                    "current_epoch": epoch,
                    "max_epochs": num_epochs,
                    "best_epoch": best_epoch,
                    "best_val_mae": float(best_val_mae),
                    "patience_counter": patience_counter,
                    "last_epoch_metrics": {
                        "train_online_mae": float(train_loss),
                        "val_r2": float(val_r2),
                        "val_mae": float(val_mae),
                        "val_rmse": float(val_rmse),
                        "learning_rate": float(current_lr),
                    },
                },
            )

            if epoch % log_every == 0 or epoch == 1 or is_best:
                marker = " [NEW MIN VAL]" if is_best else ""
                print(
                    f"Epoch {epoch:04d}/{num_epochs} | "
                    f"TRAIN online-MAE={train_loss:.6f} | "
                    f"VAL R2={val_r2:.6f} MAE={val_mae:.6f} "
                    f"RMSE={val_rmse:.6f} | LR={current_lr:.6g}{marker}"
                )

            if patience_counter >= patience:
                termination_reason = "early_stopping"
                print(
                    f"Early stopping at epoch {epoch}; minimum Val MAE was "
                    f"{best_val_mae:.6f} at epoch {best_epoch}."
                )
                break

        if best_state is None:
            raise RuntimeError("Training finished without a valid best model state.")

        last_epoch = len(history_rows)
        last_epoch_metrics, _ = _evaluate_snapshot(
            model, evaluation_loaders, device
        )
        model.load_state_dict(best_state)
        best_metrics, best_predictions = _evaluate_snapshot(
            model, evaluation_loaders, device
        )
        restored_val_mae = best_metrics["val"]["mae"]

        checkpoint = {
            "epoch": best_epoch,
            "model_state_dict": best_state,
            "optimizer_state_dict": best_optimizer_state,
            "scheduler_state_dict": best_scheduler_state,
            "model_config": best_params,
            "val_r2": best_metrics["val"]["r2"],
            "val_mae": float(restored_val_mae),
            "val_rmse": best_metrics["val"]["rmse"],
            "test_r2": best_metrics["test"]["r2"],
            "test_mae": best_metrics["test"]["mae"],
            "test_rmse": best_metrics["test"]["rmse"],
            "dataset_info": {
                "path": str(dataset_path.resolve()),
                "sha256": dataset_hash,
                "num_samples": len(dataset),
                "num_node_features": dataset.num_node_features,
                "num_edge_features": dataset.num_edge_features,
                "num_global_features": dataset.num_global_features,
            },
            "split_indices": {
                "train": train_indices.tolist(),
                "val": val_indices.tolist(),
                "test": test_indices.tolist(),
            },
            "training_info": {
                "seed": RANDOM_SEED,
                "train_ratio": 0.7,
                "val_ratio": 0.15,
                "batch_size": batch_size,
                "max_epochs": num_epochs,
                "patience": patience,
                "epochs_completed": last_epoch,
                "termination_reason": termination_reason,
                "selection_policy": "minimum_validation_mae",
                "checkpoint_state": "restored_best_validation_checkpoint",
                "run_name": run_name,
                "run_role": run_role,
                "config_policy": config_policy,
                "config_source": str(config_path) if config_path else None,
                "config_completed_at": config.get("search_info", {}).get(
                    "completed_at"
                ),
                "python_version": sys.version.split()[0],
                "torch_version": torch.__version__,
                "torch_geometric_version": torch_geometric.__version__,
                "cuda_version": torch.version.cuda,
            },
            "last_epoch_metrics": last_epoch_metrics,
            "best_checkpoint_metrics": best_metrics,
        }
        torch.save(checkpoint, model_path)

        np.savez(
            history_npz_path,
            train_losses=np.asarray(train_losses, dtype=float),
            val_losses=np.asarray(val_losses, dtype=float),
            val_r2=np.asarray(val_r2_values, dtype=float),
            val_rmse=np.asarray(val_rmse_values, dtype=float),
            learning_rates=np.asarray(learning_rates, dtype=float),
            epoch_seconds=np.asarray(epoch_seconds, dtype=float),
            best_epoch=best_epoch,
            best_val_mae=float(restored_val_mae),
            last_epoch=last_epoch,
            test_r2=best_metrics["test"]["r2"],
            test_mae=best_metrics["test"]["mae"],
            test_rmse=best_metrics["test"]["rmse"],
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
        )
        _write_csv(history_csv_path, history_rows, list(history_rows[0]))

        metric_rows = []
        for snapshot_name, snapshot_metrics in (
            ("last_epoch", last_epoch_metrics),
            ("restored_best_checkpoint", best_metrics),
        ):
            for split_name in ("train", "val", "test"):
                metric_rows.append(
                    {
                        "snapshot": snapshot_name,
                        "epoch": (
                            last_epoch
                            if snapshot_name == "last_epoch"
                            else best_epoch
                        ),
                        "split": split_name,
                        **snapshot_metrics[split_name],
                    }
                )
        _write_csv(
            metrics_csv_path,
            metric_rows,
            ["snapshot", "epoch", "split", "r2", "mae", "rmse"],
        )

        prediction_rows = []
        split_indices = {
            "train": train_indices,
            "val": val_indices,
            "test": test_indices,
        }
        for split_name in ("train", "val", "test"):
            split_predictions, split_targets = best_predictions[split_name]
            for dataset_index, target, prediction in zip(
                split_indices[split_name],
                split_targets,
                split_predictions,
            ):
                residual = float(prediction - target)
                prediction_rows.append(
                    {
                        "snapshot": "restored_best_checkpoint",
                        "split": split_name,
                        "dataset_index": int(dataset_index),
                        "target": float(target),
                        "prediction": float(prediction),
                        "residual": residual,
                        "absolute_error": abs(residual),
                    }
                )
        _write_csv(
            predictions_csv_path,
            prediction_rows,
            [
                "snapshot",
                "split",
                "dataset_index",
                "target",
                "prediction",
                "residual",
                "absolute_error",
            ],
        )

        source_dataset_info = config.get("dataset_info", {})
        metrics_payload = {
            "run": {
                "name": run_name,
                "role": run_role,
                "created_at": datetime.now().astimezone().isoformat(),
                "config_policy": config_policy,
                "config_source": str(config_path) if config_path else None,
                "config_source_sha256": (
                    compute_sha256(config_path)
                    if config_path and config_path.exists()
                    else None
                ),
                "source_config_dataset_sha256": (
                    config.get("search_info", {}).get("dataset_sha256")
                    or source_dataset_info.get("dataset_sha256")
                ),
                "source_config_dataset_samples": source_dataset_info.get(
                    "total_samples"
                ),
                "current_dataset_sha256": dataset_hash,
                "current_dataset_samples": len(dataset),
            },
            "hyperparameters": best_params,
            "model_parameters": model.count_parameters(),
            "training": {
                "seed": RANDOM_SEED,
                "batch_size": batch_size,
                "max_epochs": num_epochs,
                "patience": patience,
                "epochs_completed": last_epoch,
                "last_epoch": last_epoch,
                "best_epoch": best_epoch,
                "termination_reason": termination_reason,
                "selection_policy": "minimum_validation_mae",
                "saved_checkpoint_state": "restored_best_validation_checkpoint",
                "total_training_seconds": cumulative_seconds,
            },
            "snapshots": {
                "last_epoch": last_epoch_metrics,
                "restored_best_checkpoint": best_metrics,
            },
            "artifacts": {
                "model": str(model_path),
                "history_npz": str(history_npz_path),
                "history_csv": str(history_csv_path),
                "snapshot_metrics_csv": str(metrics_csv_path),
                "predictions_csv": str(predictions_csv_path),
            },
        }
        _write_json(metrics_json_path, metrics_payload)
        _write_json(
            progress_json_path,
            {
                "status": "complete",
                "run_name": run_name,
                "run_role": run_role,
                "completed_at": datetime.now().astimezone().isoformat(),
                "epochs_completed": last_epoch,
                "best_epoch": best_epoch,
                "best_val_mae": float(restored_val_mae),
                "termination_reason": termination_reason,
                "saved_checkpoint_state": "restored_best_validation_checkpoint",
                "metrics_json": str(metrics_json_path),
            },
        )

        print("\n" + "=" * 60)
        print("Final evaluation: last epoch vs restored minimum-validation checkpoint")
        print("=" * 60)
        _print_snapshot_metrics(
            f"LAST EPOCH MODEL (epoch {last_epoch}; not saved as final checkpoint)",
            last_epoch_metrics,
        )
        _print_snapshot_metrics(
            f"RESTORED BEST CHECKPOINT (epoch {best_epoch}; minimum Val MAE)",
            best_metrics,
        )
        print(
            "\nSaved checkpoint status: weights were rolled back to the epoch "
            "with the minimum validation MAE."
        )
        print(f"Model saved: {model_path}")
        print(f"History NPZ: {history_npz_path}")
        print(f"History CSV: {history_csv_path}")
        print(f"Metrics JSON: {metrics_json_path}")
        print(f"Metrics CSV: {metrics_csv_path}")
        print(f"Predictions CSV: {predictions_csv_path}")
        return True

    except Exception as error:
        print(f"\nTraining failed: {error}")
        import traceback

        traceback.print_exc()
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the official QM9 model from the current Optuna result."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PARAMS_DIR / "optuna_best_config.json",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATA_DIR / "qm9_prepared.joblib",
    )
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    """Official command-line entry point."""
    print("=" * 60)
    print("QM9 GNN Pretraining Script")
    print("=" * 60)

    args = parse_args()
    config_path = args.config.resolve()
    dataset_path = args.dataset.resolve()
    if not config_path.exists():
        raise SystemExit(
            f"Config file not found: {config_path}\n"
            "Run scripts/models/optuna_gnn_framework.py first."
        )
    if not dataset_path.exists():
        raise SystemExit(f"Dataset not found: {dataset_path}")

    success = pretrain_on_qm9(
        dataset_path=dataset_path,
        config=load_config(config_path),
        num_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        run_name="current_optuna_200_trial_best",
        run_role="official",
        config_path=config_path,
        model_path=MODEL_DIR / "qm9_pretrained.pt",
        artifact_dir=PARAMS_DIR,
        strict_config=True,
        log_every=args.log_every,
    )
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""使用 Optuna 最终配置在 QM9 数据集上训练预训练模型。

该入口只接受已经完成搜索和最终评估的配置。训练、验证和测试划分与
Optuna 搜索保持一致，并把数据哈希、实际划分索引和运行环境写入检查点，
便于返修阶段复核结果来源。
"""

import copy
import hashlib
import json
import sys
import warnings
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


def pretrain_on_qm9(
    dataset_path: Path,
    config: dict,
    num_epochs: int = 1000,
    patience: int = 50,
    batch_size: int = 64,
) -> bool:
    """训练并保存 QM9 预训练模型。"""
    try:
        set_seed(RANDOM_SEED)

        print("\n" + "=" * 60)
        print("Loading and validating dataset/config")
        print("=" * 60)
        dataset = PreparedGraphDataset(dataset_path)
        dataset_hash = validate_pretrain_config(config, dataset_path, dataset)

        train_indices, val_indices, test_indices = build_split_indices(len(dataset))
        train_data = [dataset[int(index)] for index in train_indices]
        val_data = [dataset[int(index)] for index in val_indices]
        test_data = [dataset[int(index)] for index in test_indices]

        print(f"  Samples: {len(dataset)}")
        print(f"  Features: node={dataset.num_node_features}, "
              f"edge={dataset.num_edge_features}, global={dataset.num_global_features}")
        print(f"  SHA-256: {dataset_hash}")
        print(f"  Split: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

        train_loader = make_train_loader(train_data, batch_size, RANDOM_SEED)
        val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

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

        train_losses = []
        val_losses = []
        best_val_mae = float("inf")
        best_epoch = 0
        patience_counter = 0
        best_state = None
        best_optimizer_state = None
        best_scheduler_state = None

        for epoch in range(1, num_epochs + 1):
            train_loss = train_epoch(model, train_loader, optimizer, device)
            val_r2, val_mae, _, _, _ = evaluate(model, val_loader, device)
            train_losses.append(train_loss)
            val_losses.append(val_mae)
            scheduler.step(val_mae)
            current_lr = optimizer.param_groups[0]["lr"]

            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"Epoch {epoch:04d}/{num_epochs}: Train Loss={train_loss:.4f}, "
                    f"Val MAE={val_mae:.4f}, Val R2={val_r2:.4f}, LR={current_lr:.6g}"
                )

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
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
                    break

        if best_state is None:
            raise RuntimeError("Training finished without a valid best model state.")

        model.load_state_dict(best_state)
        val_r2, restored_val_mae, val_rmse, _, _ = evaluate(model, val_loader, device)
        test_r2, test_mae, test_rmse, _, _ = evaluate(model, test_loader, device)

        model_path = MODEL_DIR / "qm9_pretrained.pt"
        checkpoint = {
            "epoch": best_epoch,
            "model_state_dict": best_state,
            "optimizer_state_dict": best_optimizer_state,
            "scheduler_state_dict": best_scheduler_state,
            "model_config": best_params,
            "val_r2": float(val_r2),
            "val_mae": float(restored_val_mae),
            "val_rmse": float(val_rmse),
            "test_r2": float(test_r2),
            "test_mae": float(test_mae),
            "test_rmse": float(test_rmse),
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
                "config_completed_at": config["search_info"]["completed_at"],
                "python_version": sys.version.split()[0],
                "torch_version": torch.__version__,
                "torch_geometric_version": torch_geometric.__version__,
                "cuda_version": torch.version.cuda,
            },
        }
        MODEL_DIR.mkdir(exist_ok=True, parents=True)
        torch.save(checkpoint, model_path)

        history_path = PARAMS_DIR / "qm9_pretrain_history.npz"
        PARAMS_DIR.mkdir(exist_ok=True, parents=True)
        np.savez(
            history_path,
            train_losses=np.asarray(train_losses, dtype=float),
            val_losses=np.asarray(val_losses, dtype=float),
            best_epoch=best_epoch,
            best_val_mae=float(restored_val_mae),
            test_r2=float(test_r2),
            test_mae=float(test_mae),
            test_rmse=float(test_rmse),
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
        )

        print("\n" + "=" * 60)
        print("Final evaluation")
        print("=" * 60)
        print(f"Validation MAE: {restored_val_mae:.4f}")
        print(f"Test R2/MAE/RMSE: {test_r2:.4f} / {test_mae:.4f} / {test_rmse:.4f}")
        print(f"Model saved: {model_path}")
        print(f"History saved: {history_path}")
        return True

    except Exception as error:
        print(f"\nTraining failed: {error}")
        import traceback

        traceback.print_exc()
        return False


def main() -> None:
    """命令行入口。"""
    print("=" * 60)
    print("QM9 GNN Pretraining Script")
    print("=" * 60)

    config_path = PARAMS_DIR / "optuna_best_config.json"
    dataset_path = DATA_DIR / "qm9_prepared.joblib"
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
        num_epochs=1000,
        patience=50,
        batch_size=64,
    )
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""
Optuna GNN超参数搜索框架

使用Optuna进行GNN模型结构和超参数的自动搜索。

搜索策略：
1. 数据集按70:15:15划分（训练:验证:测试），固定随机种子
2. 基础倍率BASE_UNIT=16，每层维度为倍率的1-8倍
3. GAT层数1-3层，MLP层数2-5层，注意力头2/4/8
4. 每个结构训练200次迭代，30次耐心值早停
5. 以验证集MAE作为优化目标
6. 保存最佳结构为MD报告和JSON格式
"""

import hashlib
import sys
import warnings
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import optuna
import torch
import torch_geometric
from torch_geometric.loader import DataLoader

from src import (
    PreparedGraphDataset,
    GapPredictionGNN,
    train_epoch,
    evaluate,
    set_seed,
    split_dataset,
    save_optuna_results,
    setup_training_logger,
    log_trial_start,
    log_epoch,
    log_trial_end,
    log_search_summary,
)
from src.model.gap_gnn import BASE_UNIT

# 忽略torch-scatter警告
warnings.filterwarnings("ignore", message=".*torch-scatter.*")

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

# 子目录路径
LOG_DIR = MODEL_DIR / "log"
PARAMS_DIR = MODEL_DIR / "params"

# 固定随机种子
RANDOM_SEED = 42
STUDY_NAME = "qm9_edge_aware_gnn_search"
SEARCH_SPACE_VERSION = "edge_aware_gat_v1"

# 搜索空间常量
MIN_MULTIPLIER = 1  # 最小倍率
MAX_MULTIPLIER = 8  # 最大倍率
MIN_GAT_LAYERS = 1
MAX_GAT_LAYERS = 3
MIN_MLP_LAYERS = 2
MAX_MLP_LAYERS = 5
VALID_HEADS = [2, 4, 8]


def sample_layer_dims(
    trial: optuna.Trial, 
    layer_type: str, 
    num_layers: int, 
    num_heads: int
) -> List[int]:
    """
    采样每层的维度。
    
    Args:
        trial: Optuna trial对象
        layer_type: 层类型（'gat' 或 'mlp'）
        num_layers: 层数
        num_heads: 注意力头数（仅GAT层需要，用于确保可整除）
        
    Returns:
        List[int]: 每层的维度列表
    """
    dims = []
    for i in range(num_layers):
        # 采样倍率
        multiplier = trial.suggest_int(
            f'{layer_type}_layer{i}_multiplier', 
            MIN_MULTIPLIER, 
            MAX_MULTIPLIER
        )
        dim = BASE_UNIT * multiplier
        
        # GAT层需要确保可被num_heads整除
        if layer_type == 'gat' and dim % num_heads != 0:
            # 向上取整到可整除的值
            dim = ((dim // num_heads) + 1) * num_heads
        
        dims.append(dim)
    
    return dims


def compute_sha256(path: Path) -> str:
    """Compute a stable dataset fingerprint for study provenance."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sqlite_storage_url(path: Path) -> str:
    """Return a cross-platform absolute SQLite URL for Optuna."""
    return f"sqlite:///{Path(path).resolve().as_posix()}"


def validate_search_dataset(dataset) -> None:
    """Reject inconsistent metadata or duplicate molecular identities."""
    metadata = getattr(dataset, "metadata", None)
    if metadata is None:
        raise ValueError(
            "Hyperparameter search requires metadata so molecular identity "
            "uniqueness can be verified"
        )
    if len(metadata) != len(dataset):
        raise ValueError(
            "Graph/metadata length mismatch: "
            f"{len(dataset)} graphs vs {len(metadata)} metadata rows"
        )

    smiles_col = getattr(dataset, "info", {}).get("smiles_col", "SMILES")
    if smiles_col not in metadata.columns:
        raise ValueError(f"Metadata is missing SMILES column: {smiles_col}")
    smiles = metadata[smiles_col]
    if smiles.isna().any() or smiles.astype(str).str.strip().eq("").any():
        raise ValueError("Metadata contains missing or empty SMILES values")
    duplicate_rows = smiles.duplicated(keep=False)
    if duplicate_rows.any():
        duplicate_groups = metadata.loc[duplicate_rows, smiles_col].nunique()
        raise ValueError(
            "Hyperparameter search requires unique molecular identities; "
            f"found {duplicate_groups} duplicate SMILES groups"
        )


def make_train_loader(data, batch_size: int, seed: int) -> DataLoader:
    """Build a shuffled loader whose order is isolated from model RNG use."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )


def summarize_study(study: optuna.Study) -> Dict[str, int]:
    """Return mutually exclusive trial-state counts."""
    states = optuna.trial.TrialState
    return {
        "n_total_trials": len(study.trials),
        "n_completed_trials": sum(
            trial.state == states.COMPLETE for trial in study.trials
        ),
        "n_pruned_trials": sum(
            trial.state == states.PRUNED for trial in study.trials
        ),
        "n_failed_trials": sum(
            trial.state == states.FAIL for trial in study.trials
        ),
    }


def ensure_study_signature(
    study: optuna.Study,
    expected_signature: Dict[str, Any],
) -> None:
    """Prevent resuming a persisted study with incompatible inputs."""
    existing_signature = study.user_attrs.get("search_signature")
    if existing_signature is None:
        study.set_user_attr("search_signature", expected_signature)
        return
    if existing_signature != expected_signature:
        raise ValueError(
            "Existing Optuna study was created for a different dataset or "
            "search configuration. Use a new study name/storage path."
        )


def create_objective(dataset, device, logger, num_epochs=200, patience=30, batch_size=64):
    """
    创建Optuna目标函数。
    
    Args:
        dataset: 数据集对象
        device: 计算设备
        logger: 日志记录器
        num_epochs: 每个trial的最大训练轮数
        patience: 每个trial的早停耐心值
        batch_size: 批次大小
        
    Returns:
        callable: Optuna目标函数
        tuple: (train_data, val_data, test_data)
    """
    # 划分数据集（70:15:15）
    train_data, val_data, test_data = split_dataset(
        dataset, train_ratio=0.7, val_ratio=0.15, seed=RANDOM_SEED
    )
    
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train_data)} samples (70%)")
    print(f"  Val:   {len(val_data)} samples (15%)")
    print(f"  Test:  {len(test_data)} samples (15%)")
    
    def objective(trial: optuna.Trial) -> float:
        """Optuna目标函数：返回验证集MAE。"""
        trial_number = trial.number + 1

        # 每个trial使用相同的模型随机种子和独立的DataLoader生成器，
        # 避免结果依赖trial顺序或前序trial的早停轮数。
        set_seed(RANDOM_SEED)
        trial.set_user_attr("training_seed", RANDOM_SEED)
        train_loader = make_train_loader(
            train_data,
            batch_size=batch_size,
            seed=RANDOM_SEED,
        )
        
        # 结构超参数
        num_gat_layers = trial.suggest_int(
            'num_gat_layers', MIN_GAT_LAYERS, MAX_GAT_LAYERS
        )
        num_mlp_layers = trial.suggest_int(
            'num_mlp_layers', MIN_MLP_LAYERS, MAX_MLP_LAYERS
        )
        num_heads = trial.suggest_categorical('num_heads', VALID_HEADS)
        
        # 每层维度采样
        gat_dims = sample_layer_dims(trial, 'gat', num_gat_layers, num_heads)
        mlp_dims = sample_layer_dims(trial, 'mlp', num_mlp_layers, num_heads)
        
        # 训练超参数
        dropout = trial.suggest_float('dropout', 0.1, 0.5, step=0.1)
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
        
        # 记录trial开始和超参数
        params = {
            'gat_dims': gat_dims,
            'mlp_dims': mlp_dims,
            'num_heads': num_heads,
            'dropout': dropout,
            'lr': lr,
            'weight_decay': weight_decay
        }
        log_trial_start(logger, trial_number, params)
        
        # 构建模型
        model = GapPredictionGNN(
            num_node_features=dataset.num_node_features,
            gat_dims=gat_dims,
            mlp_dims=mlp_dims,
            num_edge_features=dataset.num_edge_features,
            num_global_features=dataset.num_global_features,
            num_heads=num_heads,
            dropout=dropout
        ).to(device)
        
        # 优化器和学习率调度
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6
        )
        
        # 训练循环
        best_val_mae = float('inf')
        patience_counter = 0
        final_epoch = 0
        
        for epoch in range(1, num_epochs + 1):
            final_epoch = epoch
            
            # 训练
            train_loss = train_epoch(model, train_loader, optimizer, device)
            
            # 验证
            val_r2, val_mae, val_rmse, _, _ = evaluate(model, val_loader, device)
            
            # 学习率调度
            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step(val_mae)
            
            # 记录epoch
            is_best = val_mae < best_val_mae
            log_epoch(logger, trial_number, epoch, train_loss, val_mae, val_r2, 
                     current_lr, is_best)
            
            # 早停检查
            if is_best:
                best_val_mae = val_mae
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    log_trial_end(logger, trial_number, best_val_mae, 
                                 final_epoch, "EARLY_STOPPED")
                    break
            
            # Optuna剪枝
            trial.report(val_mae, epoch)
            if trial.should_prune():
                log_trial_end(logger, trial_number, best_val_mae, 
                             final_epoch, "PRUNED")
                raise optuna.TrialPruned()
        else:
            # 正常完成所有epochs
            log_trial_end(logger, trial_number, best_val_mae, 
                         final_epoch, "COMPLETED")
        
        return best_val_mae
    
    return objective, (train_data, val_data, test_data)


def extract_best_params(trial: optuna.Trial) -> Dict[str, Any]:
    """
    从trial中提取最佳超参数配置。
    
    Args:
        trial: Optuna trial对象
        
    Returns:
        Dict: 包含gat_dims, mlp_dims等超参数的字典
    """
    num_gat_layers = trial.params['num_gat_layers']
    num_mlp_layers = trial.params['num_mlp_layers']
    num_heads = trial.params['num_heads']
    
    gat_dims = []
    for i in range(num_gat_layers):
        multiplier = trial.params[f'gat_layer{i}_multiplier']
        dim = BASE_UNIT * multiplier
        if dim % num_heads != 0:
            dim = ((dim // num_heads) + 1) * num_heads
        gat_dims.append(dim)
    
    mlp_dims = []
    for i in range(num_mlp_layers):
        multiplier = trial.params[f'mlp_layer{i}_multiplier']
        mlp_dims.append(BASE_UNIT * multiplier)
    
    return {
        'gat_dims': gat_dims,
        'mlp_dims': mlp_dims,
        'num_heads': num_heads,
        'dropout': trial.params['dropout'],
        'lr': trial.params['lr'],
        'weight_decay': trial.params['weight_decay']
    }


def save_intermediate_results(
    study: optuna.Study,
    dataset_info: Dict[str, Any],
    search_info: Dict[str, Any],
    output_dir: Path
) -> None:
    """
    保存当前最佳搜索结果（中间结果）。
    
    Args:
        study: Optuna study对象
        dataset_info: 数据集信息字典
        search_info: 搜索配置信息字典
        output_dir: 输出目录
    """
    if len(study.trials) == 0:
        return
    
    # 获取最佳trial
    try:
        best_trial = study.best_trial
        best_value = study.best_value
    except ValueError:
        # 没有完成的trial
        return
    
    # 提取最佳参数
    best_params = extract_best_params(best_trial)
    
    # 构建结果（不含测试集评估，标记为中间结果）
    results = {
        "search_info": search_info,
        "dataset_info": dataset_info,
        "best_params": best_params,
        "best_performance": {
            "search_best_val_mae": float(best_value),
            "val_mae": None,
            "test_r2": None,
            "test_mae": None,
            "test_rmse": None,
            "note": "Intermediate result - test evaluation pending"
        },
        "study_statistics": {
            **summarize_study(study),
            "best_trial_number": best_trial.number + 1,
            "model_parameters": None
        }
    }
    
    # 保存结果
    save_optuna_results(results, output_dir)


class SearchCallback:
    """Stop after completed non-improving trials and save genuine best trials."""

    def __init__(
        self,
        dataset_info: Dict[str, Any],
        search_info: Dict[str, Any],
        output_dir: Path,
        patience: int = 30,
        save_callback: Callable = save_intermediate_results,
    ) -> None:
        self.dataset_info = dataset_info
        self.search_info = search_info
        self.output_dir = output_dir
        self.patience = patience
        self.save_callback = save_callback
        self.patience_counter = 0

    def __call__(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
    ) -> None:
        # PRUNED trials retain their final intermediate value in Optuna.
        # They must not become the callback's best result or affect patience.
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return

        if trial.number == study.best_trial.number:
            self.patience_counter = 0
            self.save_callback(
                study,
                self.dataset_info,
                self.search_info,
                self.output_dir,
            )
            print(
                "  [Auto-saved] Best config updated "
                f"(Val MAE: {study.best_value:.4f})"
            )
        else:
            self.patience_counter += 1

        if self.patience_counter >= self.patience:
            print(
                "\nSearch early stopped: No improvement for "
                f"{self.patience} completed trials"
            )
            study.stop()


def run_hyperparameter_search(
    dataset_path: Path,
    n_trials: int = 200,
    num_epochs: int = 200,
    patience: int = 30,
    batch_size: int = 64,
    search_patience: int = 30,
    storage_path: Path | None = None,
    study_name: str = STUDY_NAME,
) -> tuple[dict, Any]:
    """
    运行超参数搜索。
    
    Args:
        dataset_path: 数据集路径
        n_trials: 搜索试验次数
        num_epochs: 每个trial的最大训练轮数
        patience: 早停耐心值
        batch_size: 批次大小
        search_patience: 连续多少个完成trial未改善后停止搜索
        storage_path: Optuna SQLite数据库路径
        study_name: 可恢复的Optuna study名称
        
    Returns:
        tuple: (结果字典, logger对象)
    """
    started_at = datetime.now().isoformat()
    set_seed(RANDOM_SEED)

    LOG_DIR.mkdir(exist_ok=True, parents=True)
    PARAMS_DIR.mkdir(exist_ok=True, parents=True)
    logger = setup_training_logger(LOG_DIR, log_name="optuna_search")

    print("\n" + "=" * 60)
    print("Loading dataset")
    print("=" * 60)

    dataset_path = Path(dataset_path).resolve()
    dataset = PreparedGraphDataset(dataset_path)
    validate_search_dataset(dataset)
    dataset_sha256 = compute_sha256(dataset_path)

    print(f"\nDataset info:")
    print(f"  Samples: {len(dataset)}")
    print(f"  Node features: {dataset.num_node_features}")
    print(f"  Edge features: {dataset.num_edge_features}")
    print(f"  Global features: {dataset.num_global_features}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    print(f"\nSearch space:")
    print(f"  Base unit: {BASE_UNIT}")
    print(f"  Layer dim range: {BASE_UNIT * MIN_MULTIPLIER} - {BASE_UNIT * MAX_MULTIPLIER}")
    print(f"  GAT layers: {MIN_GAT_LAYERS} - {MAX_GAT_LAYERS}")
    print(f"  MLP layers: {MIN_MLP_LAYERS} - {MAX_MLP_LAYERS}")
    print(f"  Attention heads: {VALID_HEADS}")

    objective, (train_data, val_data, test_data) = create_objective(
        dataset, device, logger, num_epochs, patience, batch_size
    )

    dataset_info = {
        "total_samples": len(dataset),
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "test_samples": len(test_data),
        "num_node_features": dataset.num_node_features,
        "num_edge_features": dataset.num_edge_features,
        "num_global_features": dataset.num_global_features,
        "unique_molecular_identities": True,
        "dataset_sha256": dataset_sha256,
    }

    if storage_path is None:
        storage_path = PARAMS_DIR / "optuna_qm9_study.db"
    storage_path = Path(storage_path).resolve()
    storage_path.parent.mkdir(exist_ok=True, parents=True)

    search_info = {
        "n_trials": n_trials,
        "requested_total_trials": n_trials,
        "num_epochs_per_trial": num_epochs,
        "patience": patience,
        "search_patience_completed_trials": search_patience,
        "batch_size": batch_size,
        "random_seed": RANDOM_SEED,
        "base_unit": BASE_UNIT,
        "multiplier_range": [MIN_MULTIPLIER, MAX_MULTIPLIER],
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "search_space_version": SEARCH_SPACE_VERSION,
        "edge_features_used": True,
        "study_name": study_name,
        "storage_path": str(storage_path),
        "python_version": sys.version.split()[0],
        "optuna_version": optuna.__version__,
        "torch_version": str(torch.__version__),
        "torch_geometric_version": torch_geometric.__version__,
        "cuda_version": torch.version.cuda,
        "started_at": started_at,
        "timestamp": started_at,
    }

    print("\n" + "=" * 60)
    print("Starting hyperparameter search")
    print("=" * 60)

    storage_url = sqlite_storage_url(storage_path)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=50,
        ),
    )
    search_signature = {
        "dataset_sha256": dataset_sha256,
        "search_space_version": SEARCH_SPACE_VERSION,
        "random_seed": RANDOM_SEED,
        "num_epochs_per_trial": num_epochs,
        "epoch_patience": patience,
        "batch_size": batch_size,
        "num_node_features": dataset.num_node_features,
        "num_edge_features": dataset.num_edge_features,
        "num_global_features": dataset.num_global_features,
    }
    ensure_study_signature(study, search_signature)

    existing_trials = len(study.trials)
    remaining_trials = max(n_trials - existing_trials, 0)
    print(f"  Existing trials: {existing_trials}")
    print(f"  Remaining trial limit: {remaining_trials}")

    search_callback = SearchCallback(
        dataset_info=dataset_info,
        search_info=search_info,
        output_dir=PARAMS_DIR,
        patience=search_patience,
    )
    if remaining_trials > 0:
        study.optimize(
            objective,
            n_trials=remaining_trials,
            show_progress_bar=True,
            gc_after_trial=True,
            callbacks=[search_callback],
        )
    else:
        print("Requested total trial limit already reached; skipping optimization")

    trials_path = PARAMS_DIR / "optuna_trials.csv"
    study.trials_dataframe().to_csv(trials_path, index=False)

    best_trial = study.best_trial
    best_value = study.best_value
    best_params = extract_best_params(best_trial)

    print("\n" + "=" * 60)
    print("Search completed")
    print("=" * 60)
    print(f"\nBest validation MAE: {best_value:.4f}")
    print(f"\nBest hyperparameters:")
    print(f"  GAT dims: {best_params['gat_dims']}")
    print(f"  MLP dims: {best_params['mlp_dims']}")
    print(f"  Num heads: {best_params['num_heads']}")
    print(f"  Dropout: {best_params['dropout']:.1f}")
    print(f"  LR: {best_params['lr']:.6f}")
    print(f"  Weight decay: {best_params['weight_decay']:.6f}")

    print("\n" + "=" * 60)
    print("Evaluating best model on test set")
    print("=" * 60)

    # 最佳配置复训必须与搜索过程中消耗的随机数解耦。
    set_seed(RANDOM_SEED)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    train_loader = make_train_loader(
        train_data,
        batch_size=batch_size,
        seed=RANDOM_SEED,
    )
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    best_model = GapPredictionGNN(
        num_node_features=dataset.num_node_features,
        gat_dims=best_params['gat_dims'],
        mlp_dims=best_params['mlp_dims'],
        num_edge_features=dataset.num_edge_features,
        num_global_features=dataset.num_global_features,
        num_heads=best_params['num_heads'],
        dropout=best_params['dropout'],
    ).to(device)

    print(f"\nModel parameters: {best_model.count_parameters():,}")

    optimizer = torch.optim.AdamW(
        best_model.parameters(),
        lr=best_params['lr'],
        weight_decay=best_params['weight_decay'],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6
    )

    best_val_mae = float('inf')
    patience_counter = 0
    best_state = None

    for _ in range(1, num_epochs + 1):
        _ = train_epoch(best_model, train_loader, optimizer, device)
        _, val_mae, _, _, _ = evaluate(best_model, val_loader, device)
        scheduler.step(val_mae)
        
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0
            # 保存最佳状态
            best_state = {k: v.cpu().clone() for k, v in best_model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        best_model.load_state_dict(best_state)
    _, retrained_val_mae, _, _, _ = evaluate(best_model, val_loader, device)
    test_r2, test_mae, test_rmse, _, _ = evaluate(best_model, test_loader, device)

    print(f"  Retrained validation MAE: {retrained_val_mae:.4f}")
    print(f"\nTest set performance:")
    print(f"  R2:   {test_r2:.4f}")
    print(f"  MAE:  {test_mae:.4f}")
    print(f"  RMSE: {test_rmse:.4f}")

    completed_at = datetime.now().isoformat()
    search_info["completed_at"] = completed_at
    search_info["timestamp"] = completed_at
    search_info["executed_trials"] = len(study.trials)

    study_statistics = summarize_study(study)
    study_statistics.update({
        "best_trial_number": best_trial.number + 1,
        "model_parameters": best_model.count_parameters(),
        "trials_csv": str(trials_path),
    })

    results = {
        "search_info": search_info,
        "dataset_info": dataset_info,
        "best_params": best_params,
        "best_performance": {
            "search_best_val_mae": float(best_value),
            "val_mae": float(retrained_val_mae),
            "test_r2": float(test_r2),
            "test_mae": float(test_mae),
            "test_rmse": float(test_rmse),
        },
        "study_statistics": study_statistics,
    }

    test_metrics = {
        'R2': test_r2,
        'MAE': test_mae,
        'RMSE': test_rmse
    }
    log_search_summary(
        logger, best_params, retrained_val_mae, test_metrics,
        results['study_statistics']['n_completed_trials'],
        results['study_statistics']['n_pruned_trials'],
    )

    return results, logger


def main():
    """主函数。"""
    print("=" * 60)
    print("Optuna GNN Hyperparameter Search Framework")
    print("=" * 60)
    
    # 创建输出目录
    MODEL_DIR.mkdir(exist_ok=True, parents=True)
    
    # 检查数据集
    dataset_path = DATA_DIR / "qm9_prepared.joblib"
    
    if not dataset_path.exists():
        print(f"\nDataset not found: {dataset_path}")
        print("\nPlease run the following command first:")
        print("  python scripts/input_preparation/input_graph_preparation.py")
        sys.exit(1)
    
    print(f"\nDataset found: {dataset_path}")
    
    # 运行超参数搜索
    results, logger = run_hyperparameter_search(
        dataset_path=dataset_path,
        n_trials=200,
        num_epochs=200,
        patience=30,
        batch_size=64
    )
    
    # 保存结果
    PARAMS_DIR.mkdir(exist_ok=True, parents=True)
    json_path, md_path = save_optuna_results(results, PARAMS_DIR)
    print(f"\nJSON config saved: {json_path}")
    print(f"Markdown report saved: {md_path}")
    
    # 获取日志文件路径
    log_file = logger.handlers[0].baseFilename if logger.handlers else "N/A"
    
    print("\n" + "=" * 60)
    print("Hyperparameter search completed!")
    print("=" * 60)
    print(f"\nGenerated files:")
    print(f"  {json_path} - Best configuration")
    print(f"  {md_path} - Search report")
    print(f"  {log_file} - Training log")


if __name__ == "__main__":
    main()

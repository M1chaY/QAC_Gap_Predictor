"""
QAC GNN 统一微调脚本。

本文件合并原基础版和增强版：训练/验证折中流程保持不变，冻结策略与
数据增强均可独立选择。默认预设保留原增强版的 C 策略和双增强；使用
``--preset baseline`` 可得到原基础版的全量微调、无增强策略。
"""

import argparse
import sys
import warnings
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from torch_geometric.loader import DataLoader

from src.model.qac_finetune_utils import (
    evaluate_test_set_with_state,
    build_finetune_info,
    save_finetune_outputs,
)
from src import (
    PreparedGraphDataset,
    GapPredictionGNN,
    evaluate,
    set_seed
)

# 忽略torch-scatter警告
warnings.filterwarnings("ignore", message=".*torch-scatter.*")

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
PARAMS_DIR = MODEL_DIR / "params"

# 节点特征中3D坐标列索引: [one-hot(4), x, y, z, ...]
COORD_START_IDX = 4
COORD_DIM = 3


# 冻结和增强是两个正交选择：
#   A = 所有 GAT/MLP 层均训练（原基础版策略）
#   B = 冻结全部 GAT，仅训练 MLP 回归头
#   C = 仅解冻最后一层 GAT，并训练全部 MLP 回归头
# 每种冻结策略都可以搭配：无增强、仅坐标噪声、仅节点掩码或两者同时。
# 下列六个预设覆盖最常用的“无增强/双增强”组合；命令行覆盖参数可表达
# 仅启用一种增强的组合。
FINETUNE_PRESETS = {
    "baseline": {
        "freeze_strategy": "A",
        "coord_noise_std": 0.0,
        "node_mask_ratio": 0.0,
        "description": "全部参数训练，不使用数据增强（原基础版）",
    },
    "all_trainable_augmented": {
        "freeze_strategy": "A",
        "coord_noise_std": 0.01,
        "node_mask_ratio": 0.1,
        "description": "全部参数训练，同时使用坐标噪声和节点掩码",
    },
    "head_only": {
        "freeze_strategy": "B",
        "coord_noise_std": 0.0,
        "node_mask_ratio": 0.0,
        "description": "冻结全部 GAT，仅训练 MLP 回归头，不增强",
    },
    "head_only_augmented": {
        "freeze_strategy": "B",
        "coord_noise_std": 0.01,
        "node_mask_ratio": 0.1,
        "description": "冻结全部 GAT，仅训练 MLP 回归头，使用双增强",
    },
    "last_gat_plus_head": {
        "freeze_strategy": "C",
        "coord_noise_std": 0.0,
        "node_mask_ratio": 0.0,
        "description": "训练最后一层 GAT 和 MLP 回归头，不增强",
    },
    "last_gat_plus_head_augmented": {
        "freeze_strategy": "C",
        "coord_noise_std": 0.01,
        "node_mask_ratio": 0.1,
        "description": "训练最后一层 GAT 和 MLP 回归头，使用双增强（原增强版）",
    },
}
DEFAULT_PRESET = "last_gat_plus_head_augmented"


def resolve_finetune_options(
    preset: str,
    freeze_strategy: str | None = None,
    coord_noise_std: float | None = None,
    node_mask_ratio: float | None = None,
) -> dict:
    """解析预设，并允许独立覆盖冻结、坐标噪声和节点掩码。"""
    if preset not in FINETUNE_PRESETS:
        raise ValueError(
            f"Unknown preset: {preset}. Choose from {sorted(FINETUNE_PRESETS)}"
        )

    resolved = dict(FINETUNE_PRESETS[preset])
    if freeze_strategy is not None:
        resolved["freeze_strategy"] = freeze_strategy.upper()
    if coord_noise_std is not None:
        resolved["coord_noise_std"] = coord_noise_std
    if node_mask_ratio is not None:
        resolved["node_mask_ratio"] = node_mask_ratio

    if resolved["freeze_strategy"] not in {"A", "B", "C"}:
        raise ValueError("freeze_strategy must be A, B, or C")
    if resolved["coord_noise_std"] < 0:
        raise ValueError("coord_noise_std must be non-negative")
    if not 0 <= resolved["node_mask_ratio"] < 1:
        raise ValueError("node_mask_ratio must be in [0, 1)")
    return resolved


def load_pretrained_checkpoint(model_path: Path, device: torch.device):
    """
    加载预训练模型检查点。
    
    Args:
        model_path: 预训练模型路径
        device: 计算设备
        
    Returns:
        dict: 检查点字典
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Pretrained model not found: {model_path}")
    
    print(f"Loading pretrained model: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    print(f"  Best epoch: {checkpoint['epoch']}")
    print(f"  Val MAE: {checkpoint['val_mae']:.4f}")
    
    return checkpoint


def create_model_from_checkpoint(checkpoint: dict, device: torch.device):
    """
    从检查点创建并初始化模型。
    
    Args:
        checkpoint: 模型检查点
        device: 计算设备
        
    Returns:
        GapPredictionGNN: 初始化后的模型
    """
    model_config = checkpoint['model_config']
    dataset_info = checkpoint['dataset_info']
    
    model = GapPredictionGNN(
        num_node_features=dataset_info['num_node_features'],
        gat_dims=model_config['gat_dims'],
        mlp_dims=model_config['mlp_dims'],
        num_edge_features=dataset_info.get('num_edge_features', 1),
        num_global_features=dataset_info['num_global_features'],
        num_heads=model_config['num_heads'],
        dropout=model_config['dropout']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    return model


def resolve_weight_decay(
    checkpoint: dict,
    model_config: dict,
    default_weight_decay: float = 1e-4,
) -> tuple[float, str]:
    """
    解析微调使用的weight_decay，优先使用预训练时优化器中的真实值。

    Args:
        checkpoint: 预训练检查点
        model_config: 模型配置字典
        default_weight_decay: 默认值

    Returns:
        tuple: (weight_decay, 来源描述)
    """
    optimizer_state = checkpoint.get('optimizer_state_dict', None)
    if optimizer_state and optimizer_state.get('param_groups'):
        wd = optimizer_state['param_groups'][0].get('weight_decay', None)
        if wd is not None:
            return float(wd), "checkpoint.optimizer_state_dict.param_groups[0].weight_decay"

    if 'weight_decay' in model_config:
        return float(model_config['weight_decay']), "checkpoint.model_config.weight_decay"

    return float(default_weight_decay), f"default({default_weight_decay})"


def augment_graph_batch(
    data,
    coord_noise_std: float,
    node_mask_ratio: float,
):
    """
    对批图数据执行增强：坐标高斯噪声 + 节点特征随机Mask。

    Args:
        data: PyG Batch数据
        coord_noise_std: 坐标噪声标准差
        node_mask_ratio: 节点特征mask比例

    Returns:
        Batch: 增强后的批数据
    """
    if not hasattr(data, 'x') or data.x is None:
        return data

    data_aug = data.clone()
    data_aug.x = data_aug.x.clone()
    x = data_aug.x

    # 随机mask节点特征（与坐标噪声解耦：不mask xyz列）
    if node_mask_ratio > 0:
        feat_dim = x.size(1)
        coord_end_idx = min(COORD_START_IDX + COORD_DIM, feat_dim)
        mask = torch.rand_like(x) < node_mask_ratio
        if feat_dim > COORD_START_IDX:
            mask[:, COORD_START_IDX:coord_end_idx] = False
        x = x.masked_fill(mask, 0.0)

    # 对坐标列添加高斯噪声
    if coord_noise_std > 0 and x.size(1) > COORD_START_IDX:
        coord_end_idx = min(COORD_START_IDX + COORD_DIM, x.size(1))
        noise = torch.randn_like(x[:, COORD_START_IDX:coord_end_idx]) * coord_noise_std
        x[:, COORD_START_IDX:coord_end_idx] = x[:, COORD_START_IDX:coord_end_idx] + noise

    data_aug.x = x
    return data_aug


def train_epoch_with_augmentation(
    model,
    loader,
    optimizer,
    device,
    coord_noise_std: float,
    node_mask_ratio: float,
    loss_name: str = "mae",
    freeze_frozen_batchnorm_stats: bool = False,
) -> float:
    """训练一个epoch，训练阶段对输入图执行数据增强。"""
    model.train()
    if freeze_frozen_batchnorm_stats:
        # requires_grad=False alone does not stop BatchNorm running-stat updates.
        # Keep only fully frozen BatchNorm modules in evaluation mode.
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                parameters = list(module.parameters(recurse=False))
                if parameters and not any(parameter.requires_grad for parameter in parameters):
                    module.eval()
    total_loss = 0.0

    for data in loader:
        data = data.to(device)
        data = augment_graph_batch(data, coord_noise_std, node_mask_ratio)

        optimizer.zero_grad()
        out = model(data)
        predictions = out.reshape(-1)
        targets = data.y.reshape(-1)
        if loss_name == "mae":
            loss = F.l1_loss(predictions, targets)
        elif loss_name == "mse":
            loss = F.mse_loss(predictions, targets)
        elif loss_name == "mae_mse":
            loss = 0.5 * F.l1_loss(predictions, targets) + 0.5 * F.mse_loss(
                predictions, targets
            )
        elif loss_name == "huber":
            loss = F.huber_loss(predictions, targets, delta=0.5)
        else:
            raise ValueError(
                f"Unsupported loss_name: {loss_name}. "
                "Use mae, mse, mae_mse, or huber."
            )
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * data.num_graphs

    return total_loss / len(loader.dataset)


def configure_trainable_layers(model: GapPredictionGNN, strategy: str = "C") -> dict:
    """
    配置可训练层。

    策略说明：
    - A: 全部层参与微调（不冻结）
    - B: 冻结全部GAT层，仅训练MLP头部
    - C: 冻结前面GAT层，仅训练最后一层GAT和全部MLP头部

    Args:
        model: GNN模型
        strategy: 微调策略

    Returns:
        dict: 训练参数统计信息
    """
    normalized = strategy.strip().upper()

    # 为兼容旧配置，保留别名写法
    if strategy == "last_gat_only":
        normalized = "C"
    elif strategy == "all_trainable":
        normalized = "A"
    elif strategy == "head_only":
        normalized = "B"

    # 默认先全部冻结，后续按策略定向解冻
    for param in model.parameters():
        param.requires_grad = False

    if normalized == "A":
        # A: 全部可训练
        for param in model.parameters():
            param.requires_grad = True
        strategy_desc = "all_trainable"
    elif normalized == "B":
        # B: 仅训练MLP头部
        model.mlp_layers.requires_grad_(True)
        model.mlp_bns.requires_grad_(True)
        model.output_layer.requires_grad_(True)
        strategy_desc = "head_only"
    elif normalized == "C":
        # C: 最后一层GAT + MLP头部
        model.gat_layers[-1].requires_grad_(True)
        model.gat_bns[-1].requires_grad_(True)
        model.mlp_layers.requires_grad_(True)
        model.mlp_bns.requires_grad_(True)
        model.output_layer.requires_grad_(True)
        strategy_desc = "last_gat_plus_head"
    else:
        raise ValueError(
            f"Unsupported fine-tune strategy: {strategy}. Use A, B, or C."
        )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'strategy': normalized,
        'strategy_desc': strategy_desc,
        'trainable_params': trainable_params,
        'total_params': total_params,
        'trainable_ratio': trainable_params / total_params if total_params > 0 else 0.0,
    }


def run_single_fold(
    fold_idx: int,
    n_folds: int,
    fold_train: list,
    fold_val: list,
    checkpoint: dict,
    device: torch.device,
    freeze_strategy: str,
    batch_size: int,
    lr: float,
    weight_decay: float,
    num_epochs: int,
    patience: int,
    coord_noise_std: float,
    node_mask_ratio: float,
    min_delta: float,
) -> dict:
    """执行单折严格CV训练并返回该折结果。"""
    train_loader = DataLoader(fold_train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(fold_val, batch_size=batch_size, shuffle=False)

    print("-" * 60)
    print(f"Fold {fold_idx}/{n_folds}: Train {len(fold_train)}, Val {len(fold_val)}")

    # 每一折都从同一预训练权重重新开始，确保折间独立
    model = create_model_from_checkpoint(checkpoint, device)
    trainable_stats = configure_trainable_layers(model, strategy=freeze_strategy)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if len(trainable_params) == 0:
        raise RuntimeError("No trainable parameters after applying freeze strategy")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-7
    )

    print(f"Model parameters: {model.count_parameters():,}")
    print(
        f"Trainable parameters: {trainable_stats['trainable_params']:,} / "
        f"{trainable_stats['total_params']:,} "
        f"({trainable_stats['trainable_ratio']:.2%})"
    )

    epoch_train_losses = []
    epoch_val_losses = []
    best_mae = float('inf')
    best_epoch = 0
    best_state = None
    patience_counter = 0

    for epoch in range(1, num_epochs + 1):
        # 训练阶段启用增强；验证阶段不做增强
        train_loss = train_epoch_with_augmentation(
            model,
            train_loader,
            optimizer,
            device,
            coord_noise_std=coord_noise_std,
            node_mask_ratio=node_mask_ratio,
        )
        _, val_mae, _, _, _ = evaluate(model, val_loader, device)

        epoch_train_losses.append(train_loss)
        epoch_val_losses.append(val_mae)

        scheduler.step(val_mae)
        current_lr = optimizer.param_groups[0]['lr']

        is_new_best = val_mae < best_mae - min_delta
        if epoch % 10 == 0 or epoch == 1 or is_new_best:
            best_marker = " *NEW BEST*" if is_new_best else ""
            print(
                f"Fold {fold_idx:02d} | Epoch {epoch:04d}/{num_epochs}: "
                f"Train Loss={train_loss:.4f}, "
                f"Val MAE={val_mae:.4f} | "
                f"LR={current_lr:.2e}{best_marker}"
            )

        if is_new_best:
            best_mae = val_mae
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping in fold {fold_idx} at epoch {epoch}")
                print(f"  No improvement > {min_delta} for {patience} epochs")
                break

    if best_state is None:
        # 兜底逻辑：理论上几乎不会触发，确保best_state始终可用
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = len(epoch_val_losses)
        best_mae = float(np.min(epoch_val_losses))

    print(f"Fold {fold_idx} done: Best Val MAE={best_mae:.4f} at epoch {best_epoch}")
    return {
        'best_state': best_state,
        'best_epoch': best_epoch,
        'best_mae': best_mae,
        'epoch_train_losses': np.array(epoch_train_losses, dtype=float),
        'epoch_val_losses': np.array(epoch_val_losses, dtype=float),
        'trainable_stats': trainable_stats,
    }


def build_split_indices(
    total_size: int,
    num_samples: int,
    seed: int,
    legacy_split: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """构建训练/测试索引，支持旧版与新版随机划分方式。"""
    if legacy_split:
        # 旧版行为：RandomState(seed).permutation
        all_indices = np.random.RandomState(seed).permutation(total_size)
    else:
        # 新版行为：default_rng(seed).permutation
        all_indices = np.random.default_rng(seed).permutation(total_size)
    return all_indices[:num_samples], all_indices[num_samples:]


def build_fixed_split_indices(
    total_size: int,
    fixed_test_indices: list[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """以固定测试索引构建互斥且完整覆盖数据集的训练/测试划分。"""
    test_indices = np.asarray(fixed_test_indices, dtype=int)
    if test_indices.ndim != 1 or len(test_indices) == 0:
        raise ValueError("fixed_test_indices must be a non-empty 1-D sequence")
    if len(np.unique(test_indices)) != len(test_indices):
        raise ValueError("fixed_test_indices contains duplicate indices")
    if test_indices.min() < 0 or test_indices.max() >= total_size:
        raise ValueError("fixed_test_indices contains out-of-range indices")
    test_index_set = set(test_indices.tolist())
    train_indices = np.asarray(
        [index for index in range(total_size) if index not in test_index_set],
        dtype=int,
    )
    return train_indices, test_indices


def run_final_retrain_on_full_train(
    checkpoint: dict,
    train_data: list,
    device: torch.device,
    freeze_strategy: str,
    batch_size: int,
    lr: float,
    weight_decay: float,
    retrain_epochs: int,
    coord_noise_std: float,
    node_mask_ratio: float,
) -> tuple[dict, dict]:
    """在全部训练池样本上重训最终模型（用于与旧流程可比）。"""
    model = create_model_from_checkpoint(checkpoint, device)
    trainable_stats = configure_trainable_layers(model, strategy=freeze_strategy)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if len(trainable_params) == 0:
        raise RuntimeError("No trainable parameters after applying freeze strategy")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    print("\n" + "=" * 60)
    print("Final retrain on full train pool")
    print("=" * 60)
    print(f"Train samples: {len(train_data)}")
    print(f"Retrain epochs: {retrain_epochs}")

    for epoch in range(1, retrain_epochs + 1):
        train_loss = train_epoch_with_augmentation(
            model,
            train_loader,
            optimizer,
            device,
            coord_noise_std=coord_noise_std,
            node_mask_ratio=node_mask_ratio,
        )
        if epoch % 10 == 0 or epoch == 1 or epoch == retrain_epochs:
            print(f"Final Epoch {epoch:04d}/{retrain_epochs}: Train Loss={train_loss:.4f}")

    final_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    return final_state, trainable_stats


def finetune_on_qac(
    pretrained_path: Path,
    dataset_path: Path,
    num_samples: int = 50,
    n_folds: int = 5,
    num_epochs: int = 200,
    patience: int = 30,
    batch_size: int = 4,
    lr: float = 1e-4,
    freeze_strategy: str = "C",
    legacy_split: bool = True,
    coord_noise_std: float = 0.01,
    node_mask_ratio: float = 0.1,
    seed: int = 42,
    output_suffix: str | None = None,
    preset_name: str | None = None,
    fixed_test_indices: list[int] | np.ndarray | None = None,
    split_manifest_path: Path | None = None,
) -> bool:
    """
    使用QAC数据集执行统一微调流程。

    训练池沿用项目既有折中方案：同一模型在每个epoch依次遍历各折训练集，
    再汇总各折验证MAE；外部测试集始终不参与训练和早停。
    
    Args:
        pretrained_path: 预训练模型路径
        dataset_path: QAC数据集路径
        num_samples: 用于训练的样本数量
        n_folds: 交叉验证折数
        num_epochs: 最大训练轮数
        patience: 早停耐心值
        batch_size: 批次大小
        lr: 初始学习率
        freeze_strategy: 微调冻结策略（A/B/C）
            A=全部可训练, B=仅MLP头部, C=最后一层GAT+MLP头部
        legacy_split: 是否使用旧版随机划分（RandomState）
        coord_noise_std: 坐标高斯噪声标准差
        node_mask_ratio: 节点特征随机mask比例
        seed: 随机种子
        output_suffix: 输出文件名后缀；为空时保持原有文件名
        preset_name: 可选的预设名称，仅用于保存实验溯源信息
        fixed_test_indices: 可选的固定独立测试集索引；提供后不再用训练种子划分测试集
        split_manifest_path: 固定测试集清单路径，仅用于保存实验溯源信息
        
    Returns:
        bool: 是否成功
    """
    try:
        set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载预训练检查点
        print("\n" + "=" * 60)
        print("Loading pretrained model")
        print("=" * 60)

        checkpoint = load_pretrained_checkpoint(pretrained_path, device)
        model_config = checkpoint['model_config']
        weight_decay, weight_decay_source = resolve_weight_decay(checkpoint, model_config)

        print(f"\nModel config:")
        print(f"  GAT dims: {model_config['gat_dims']}")
        print(f"  MLP dims: {model_config['mlp_dims']}")
        print(f"  Weight decay: {weight_decay:.6g} ({weight_decay_source})")

        # 加载QAC数据集
        print("\n" + "=" * 60)
        print("Loading QAC dataset")
        print("=" * 60)

        dataset = PreparedGraphDataset(dataset_path)
        expected_edge_features = checkpoint['dataset_info'].get(
            'num_edge_features', 1
        )
        if dataset.num_edge_features != expected_edge_features:
            raise ValueError(
                "Edge feature mismatch: pretrained model expects "
                f"{expected_edge_features}, but QAC dataset provides "
                f"{dataset.num_edge_features}"
            )
        print(f"\nDataset info:")
        print(f"  Total samples: {len(dataset)}")
        print(f"  Node features: {dataset.num_node_features}")
        print(f"  Edge features: {dataset.num_edge_features}")
        print(f"  Global features: {dataset.num_global_features}")

        # 划分训练集和测试集。固定测试集模式下，训练种子不得改变测试身份。
        if fixed_test_indices is not None:
            train_indices, test_indices = build_fixed_split_indices(
                total_size=len(dataset),
                fixed_test_indices=fixed_test_indices,
            )
            num_samples = len(train_indices)
            split_policy = "fixed_independent_test_manifest"
        else:
            if num_samples > len(dataset):
                print(f"Warning: requested {num_samples}, only {len(dataset)} available")
                num_samples = len(dataset)
            train_indices, test_indices = build_split_indices(
                total_size=len(dataset),
                num_samples=num_samples,
                seed=seed,
                legacy_split=legacy_split,
            )
            split_policy = "seed_dependent_legacy" if legacy_split else "seed_dependent"
        train_data = [dataset[i] for i in train_indices]
        test_data = [dataset[i] for i in test_indices]

        print(f"\nData split:")
        print(f"  Train (for CV): {len(train_data)} samples")
        print(f"  Test: {len(test_data)} samples")
        print(f"  Split policy: {split_policy}")
        print(f"\nDevice: {device}")

        print("\n" + "=" * 60)
        print(f"{n_folds}-Fold Cross Validation Finetuning")
        print("=" * 60)
        print(f"Learning rate: {lr}")
        print(f"Freeze strategy: {freeze_strategy} (A/B/C)")
        print(f"Legacy split: {legacy_split}")
        print(f"Coord noise std: {coord_noise_std}")
        print(f"Node mask ratio: {node_mask_ratio}")
        print(f"Epochs: {num_epochs}, Patience: {patience}\n")

        if len(train_data) < n_folds:
            raise ValueError(
                f"Train samples ({len(train_data)}) must be >= n_folds ({n_folds})"
            )

        # 原始五折逻辑：单一模型，每个epoch依次使用5折训练，再对5折验证集评估
        fold_splits = list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(train_data))
        fold_loaders = []
        for fold_idx, (train_idx, val_idx) in enumerate(fold_splits, start=1):
            fold_train = [train_data[i] for i in train_idx]
            fold_val = [train_data[i] for i in val_idx]
            train_loader = DataLoader(fold_train, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(fold_val, batch_size=batch_size, shuffle=False)
            fold_loaders.append((train_loader, val_loader))
            print(f"Fold {fold_idx}: Train {len(fold_train)}, Val {len(fold_val)}")

        model = create_model_from_checkpoint(checkpoint, device)
        trainable_stats = configure_trainable_layers(model, strategy=freeze_strategy)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if len(trainable_params) == 0:
            raise RuntimeError("No trainable parameters after applying freeze strategy")

        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-7
        )

        print(f"\nModel parameters: {model.count_parameters():,}")
        print(
            f"Trainable parameters: {trainable_stats['trainable_params']:,} / "
            f"{trainable_stats['total_params']:,} "
            f"({trainable_stats['trainable_ratio']:.2%})"
        )

        min_delta = 1e-4
        best_avg_mae = float('inf')
        best_epoch = 0
        best_state = None
        patience_counter = 0

        epoch_train_losses = []
        epoch_val_losses = []
        fold_val_losses = [[] for _ in range(n_folds)]

        print("\nSequential 5-Fold training started...\n")
        for epoch in range(1, num_epochs + 1):
            epoch_fold_train = []
            epoch_fold_val = []

            # 每个epoch内遍历5折进行训练
            for train_loader, _ in fold_loaders:
                train_loss = train_epoch_with_augmentation(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    coord_noise_std=coord_noise_std,
                    node_mask_ratio=node_mask_ratio,
                )
                epoch_fold_train.append(train_loss)

            # 每个epoch后对5折验证集评估
            for fold_idx, (_, val_loader) in enumerate(fold_loaders):
                _, val_mae, _, _, _ = evaluate(model, val_loader, device)
                epoch_fold_val.append(val_mae)
                fold_val_losses[fold_idx].append(val_mae)

            avg_train_loss = float(np.mean(epoch_fold_train))
            avg_val_mae = float(np.mean(epoch_fold_val))
            epoch_train_losses.append(avg_train_loss)
            epoch_val_losses.append(avg_val_mae)

            scheduler.step(avg_val_mae)
            current_lr = optimizer.param_groups[0]['lr']

            is_new_best = avg_val_mae < best_avg_mae - min_delta
            if epoch % 10 == 0 or epoch == 1 or is_new_best:
                fold_maes = ", ".join([f"{mae:.4f}" for mae in epoch_fold_val])
                best_marker = " *NEW BEST*" if is_new_best else ""
                print(
                    f"Epoch {epoch:04d}/{num_epochs}: "
                    f"Train Loss={avg_train_loss:.4f}, "
                    f"Avg Val MAE={avg_val_mae:.4f} | "
                    f"LR={current_lr:.2e}{best_marker}"
                )
                print(f"         Fold MAEs: [{fold_maes}]")

            if is_new_best:
                best_avg_mae = avg_val_mae
                best_epoch = epoch
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch}")
                    print(f"  No improvement > {min_delta} for {patience} epochs")
                    break

        if best_state is None:
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = len(epoch_val_losses)
            best_avg_mae = float(np.min(epoch_val_losses))

        fold_best_maes = [float(np.min(losses)) for losses in fold_val_losses]
        fold_best_epochs = [int(np.argmin(losses)) + 1 for losses in fold_val_losses]
        best_fold_idx = int(np.argmin(fold_best_maes))

        print("\n" + "=" * 60)
        print("Sequential CV summary")
        print("=" * 60)
        for i, (mae, ep) in enumerate(zip(fold_best_maes, fold_best_epochs), start=1):
            print(f"Fold {i}: Best Val MAE={mae:.4f} at epoch {ep}")
        print(f"Best Avg Val MAE: {best_avg_mae:.4f} at epoch {best_epoch}")

        print("\n" + "=" * 60)
        print("Test set evaluation")
        print("=" * 60)
        test_r2, test_mae, test_rmse, has_test_set = evaluate_test_set_with_state(
            create_model_fn=create_model_from_checkpoint,
            evaluate_fn=evaluate,
            checkpoint=checkpoint,
            best_state=best_state,
            test_data=test_data,
            batch_size=batch_size,
            device=device,
        )

        suffix = f"_{output_suffix}" if output_suffix else ""
        finetuned_path = MODEL_DIR / f"qac_finetuned{suffix}.pt"
        history_path = PARAMS_DIR / f"qac_finetune_history{suffix}.npz"
        finetune_info = build_finetune_info(
            num_samples=num_samples,
            n_folds=n_folds,
            has_test_set=has_test_set,
            freeze_strategy=freeze_strategy,
            trainable_stats=trainable_stats,
            lr=lr,
            weight_decay=weight_decay,
            weight_decay_source=weight_decay_source,
            coord_noise_std=coord_noise_std,
            node_mask_ratio=node_mask_ratio,
            pretrained_path=pretrained_path,
        )
        finetune_info["legacy_split"] = legacy_split
        finetune_info["seed"] = seed
        finetune_info["split_policy"] = split_policy
        finetune_info["split_manifest_path"] = (
            str(split_manifest_path.resolve()) if split_manifest_path else None
        )
        # 保存实际使用的索引，绘图和复现实验不再依赖重新抽样。
        finetune_info["train_indices"] = train_indices.tolist()
        finetune_info["test_indices"] = test_indices.tolist()
        finetune_info["preset_name"] = preset_name
        finetune_info["final_retrain_epochs"] = 0
        finetune_info["final_model_source"] = "sequential_cv_best_epoch"
        finetune_info["cv_selected_best_fold"] = best_fold_idx + 1

        save_finetune_outputs(
            params_dir=PARAMS_DIR,
            finetuned_path=finetuned_path,
            history_path=history_path,
            best_state=best_state,
            model_config=model_config,
            best_epoch=best_epoch,
            best_avg_mae=best_avg_mae,
            test_r2=test_r2,
            test_mae=test_mae,
            test_rmse=test_rmse,
            dataset=dataset,
            finetune_info=finetune_info,
            epoch_train_losses=np.array(epoch_train_losses, dtype=float),
            epoch_val_losses=np.array(epoch_val_losses, dtype=float),
            fold_val_losses=np.array(fold_val_losses, dtype=float),
            fold_best_maes=fold_best_maes,
            fold_best_epochs=fold_best_epochs,
            best_fold_idx=best_fold_idx,
            has_test_set=has_test_set,
        )

        return True

    except Exception as e:
        print(f"\nFinetuning failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def parse_args() -> argparse.Namespace:
    """解析统一微调入口参数。"""
    parser = argparse.ArgumentParser(
        description="Fine-tune the QM9-pretrained GNN on QAC data."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(FINETUNE_PRESETS),
        default=DEFAULT_PRESET,
        help=(
            "Strategy preset. The default preserves the former enhanced "
            "C-strategy with coordinate noise and node masking."
        ),
    )
    parser.add_argument(
        "--freeze-strategy",
        choices=("A", "B", "C"),
        default=None,
        help="Override the preset: A=all, B=head only, C=last GAT plus head.",
    )
    parser.add_argument(
        "--coord-noise-std",
        type=float,
        default=None,
        help="Override coordinate Gaussian-noise std; use 0 to disable.",
    )
    parser.add_argument(
        "--node-mask-ratio",
        type=float,
        default=None,
        help="Override node-feature mask ratio in [0, 1); use 0 to disable.",
    )
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--num-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001531)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-suffix",
        default=None,
        help="Optional suffix for model/history filenames.",
    )
    return parser.parse_args()


def main():
    """主函数。"""
    args = parse_args()
    options = resolve_finetune_options(
        preset=args.preset,
        freeze_strategy=args.freeze_strategy,
        coord_noise_std=args.coord_noise_std,
        node_mask_ratio=args.node_mask_ratio,
    )

    print("=" * 60)
    print("QAC GNN Unified Finetuning Script")
    print("=" * 60)
    print(f"Preset: {args.preset}")
    print(f"Description: {options['description']}")
    print(f"Freeze strategy: {options['freeze_strategy']}")
    print(f"Coordinate noise std: {options['coord_noise_std']}")
    print(f"Node mask ratio: {options['node_mask_ratio']}")
    
    pretrained_path = MODEL_DIR / "qm9_pretrained.pt"
    dataset_path = DATA_DIR / "qac_prepared.joblib"
    
    # 检查文件存在性
    if not pretrained_path.exists():
        print(f"Error: Pretrained model not found: {pretrained_path}")
        sys.exit(1)
    
    if not dataset_path.exists():
        print(f"Error: Dataset not found: {dataset_path}")
        sys.exit(1)
    
    # 默认仍使用100条训练池数据和外部测试集；冻结与增强由预设统一控制。
    success = finetune_on_qac(
        pretrained_path=pretrained_path,
        dataset_path=dataset_path,
        num_samples=args.num_samples,
        n_folds=args.n_folds,
        num_epochs=args.num_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        freeze_strategy=options["freeze_strategy"],
        legacy_split=True,
        coord_noise_std=options["coord_noise_std"],
        node_mask_ratio=options["node_mask_ratio"],
        seed=args.seed,
        output_suffix=args.output_suffix,
        preset_name=args.preset,
    )
    
    if success:
        print("\n" + "=" * 60)
        print("Finetuning completed successfully")
        print("=" * 60)
    else:
        print("\nFinetuning failed")
        sys.exit(1)


if __name__ == "__main__":
    main()

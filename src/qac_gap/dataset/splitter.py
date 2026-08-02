"""
数据集划分工具

提供数据集划分和随机种子设置功能。
"""

import numpy as np
import torch


def set_seed(seed: int):
    """
    设置全局随机种子以确保可复现性。

    Args:
        seed: 随机种子值
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def build_three_way_split_indices(
    total_size: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the historical RandomState-based train/validation/test indices."""
    if total_size < 0:
        raise ValueError("total_size cannot be negative")
    if not 0 <= train_ratio <= 1 or not 0 <= val_ratio <= 1:
        raise ValueError("split ratios must be between zero and one")
    if train_ratio + val_ratio > 1:
        raise ValueError("train_ratio + val_ratio cannot exceed one")

    indices = np.random.RandomState(seed).permutation(total_size)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    return (
        indices[:train_size],
        indices[train_size : train_size + val_size],
        indices[train_size + val_size :],
    )


def build_train_test_indices(
    total_size: int,
    num_samples: int,
    seed: int,
    *,
    legacy_split: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the configurable historical/default RNG train-test split."""
    if not 0 <= num_samples <= total_size:
        raise ValueError("num_samples must be within the dataset range")
    if legacy_split:
        all_indices = np.random.RandomState(seed).permutation(total_size)
    else:
        all_indices = np.random.default_rng(seed).permutation(total_size)
    return all_indices[:num_samples], all_indices[num_samples:]


def build_fixed_train_test_indices(
    total_size: int,
    fixed_test_indices: list[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a complete, disjoint split from an immutable Test index list."""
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


def split_dataset(dataset, train_ratio=0.7, val_ratio=0.15, seed=42):
    """
    按比例划分数据集为训练集、验证集和测试集。

    Args:
        dataset: 数据集（支持索引访问）
        train_ratio: 训练集比例（默认0.7）
        val_ratio: 验证集比例（默认0.15）
        seed: 随机种子（默认42）

    Returns:
        tuple: (训练集列表, 验证集列表, 测试集列表)

    Example:
        >>> train, val, test = split_dataset(dataset, 0.7, 0.15, seed=42)
        >>> print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    """
    train_indices, val_indices, test_indices = build_three_way_split_indices(
        len(dataset),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    train_dataset = [dataset[i] for i in train_indices]
    val_dataset = [dataset[i] for i in val_indices]
    test_dataset = [dataset[i] for i in test_indices]

    return train_dataset, val_dataset, test_dataset

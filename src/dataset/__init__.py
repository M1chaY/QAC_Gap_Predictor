"""
数据集封装模块

提供PyTorch Geometric数据集封装和转换流水线。
"""

from src.dataset.csv_loader import load_graph_dataset, QACGapDataset
from src.dataset.joblib_loader import load_prepared_dataset, PreparedGraphDataset
from src.dataset.pipeline import (
    convert_smiles_to_graphs,
    convert_smiles_to_graphs_with_report,
)
from src.dataset.feature_pipeline import compute_global_features
from src.dataset.splitter import set_seed, split_dataset

__all__ = [
    "load_graph_dataset",
    "QACGapDataset",
    "load_prepared_dataset",
    "PreparedGraphDataset",
    "convert_smiles_to_graphs",
    "convert_smiles_to_graphs_with_report",
    "compute_global_features",
    "set_seed",
    "split_dataset",
]

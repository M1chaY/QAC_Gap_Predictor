"""
QM9数据预处理器

提供分子描述符计算功能。
"""

from typing import Optional

from qac_gap.molecule.features import compute_features_from_smiles


def compute_molecular_descriptors(smiles: str) -> Optional[dict]:
    """
    从SMILES提取分子级全局描述符。

    Args:
        smiles: 分子的SMILES字符串

    Returns:
        dict: 包含mol_weight, num_rotatable_bonds, bertz_ct，失败返回None
    """
    # Keep the historical QM9 API, but delegate to the descriptor function
    # shared by QM9 pretraining and QAC fine-tuning/prediction.
    return compute_features_from_smiles(smiles)

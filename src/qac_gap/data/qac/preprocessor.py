"""从已验证QAC集合提取人工DFT金值的最小派生表。"""

from pathlib import Path

import numpy as np
import pandas as pd

from qac_gap.io.integrity import (
    check_data_integrity,
    compute_file_hash,
    get_checksum_metadata,
    save_checksum,
)
from qac_gap.molecule.identity import (
    canonicalize_smiles_column,
    smiles_identity_policy,
)
from qac_gap.molecule.runtime import rdkit_provenance


def preprocess_qac_dataset(
    smiles_csv: Path,
    gap_xlsx: Path,
    output_csv: Path,
    smiles_col: str = "SMILES",
    target_col: str = "gap",
    skip_existing: bool = True,
) -> pd.DataFrame:
    """输出严格两列的DFT金值表：``SMILES``和``gap``。

    实验顺序是先生成并验证QAC，再选择其中部分结构进行人工DFT，因此：
    - 已验证候选表决定允许出现的SMILES集合；
    - Excel仅提供SMILES与DFT gap；其他历史描述符不进入派生训练表；
    - 图数据阶段再统一使用当前RDKit计算模型描述符。
    """
    smiles_csv = Path(smiles_csv)
    gap_xlsx = Path(gap_xlsx)
    output_csv = Path(output_csv)
    if not smiles_csv.exists():
        raise FileNotFoundError(f"Validated QAC table not found: {smiles_csv}")
    if not gap_xlsx.exists():
        raise FileNotFoundError(f"DFT gold file not found: {gap_xlsx}")

    source_hashes = {
        "validated_smiles_md5": compute_file_hash(str(smiles_csv)),
        "dft_gold_md5": compute_file_hash(str(gap_xlsx)),
    }
    identity_metadata = {
        **rdkit_provenance(),
        "smiles_identity_policy": smiles_identity_policy(
            reject_chirality=False
        ),
    }
    if skip_existing and output_csv.exists() and check_data_integrity(
        str(output_csv), verbose=False
    ):
        checksum = get_checksum_metadata(str(output_csv)) or {}
        metadata = checksum.get("metadata", {})
        expected_metadata = {**source_hashes, **identity_metadata}
        if all(
            metadata.get(key) == value
            for key, value in expected_metadata.items()
        ):
            existing = pd.read_csv(output_csv)
            if list(existing.columns) == [smiles_col, target_col]:
                print(f"Loading current DFT gold table: {output_csv}")
                return existing

    validated = pd.read_csv(smiles_csv)
    missing_validated = sorted({smiles_col} - set(validated.columns))
    if missing_validated:
        raise ValueError(
            f"Validated QAC table is missing columns: {missing_validated}"
        )
    validated = canonicalize_smiles_column(
        validated,
        smiles_col,
        label="Validated QAC table",
        reject_chirality=False,
    )

    gold_source = pd.read_excel(gap_xlsx)
    missing_gold = sorted({smiles_col, target_col} - set(gold_source.columns))
    if missing_gold:
        raise ValueError(f"DFT gold file is missing columns: {missing_gold}")
    gold_source = canonicalize_smiles_column(
        gold_source,
        smiles_col,
        label="DFT gold table",
        reject_chirality=False,
    )

    gold = gold_source[[smiles_col, target_col]].copy()
    gold[target_col] = pd.to_numeric(gold[target_col], errors="coerce")
    gold = gold[np.isfinite(gold[target_col])].copy()
    if (gold[target_col] < 0).any():
        raise ValueError("DFT gap contains negative values.")

    validated_set = set(validated[smiles_col])
    missing_from_validation = gold.loc[
        ~gold[smiles_col].isin(validated_set), smiles_col
    ].tolist()
    if missing_from_validation:
        raise ValueError(
            "DFT gold contains SMILES absent from the previously validated QAC set: "
            f"{missing_from_validation[:10]}"
        )

    gold.reset_index(drop=True, inplace=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    gold.to_csv(output_csv, index=False)
    save_checksum(
        str(output_csv),
        {
            "type": "qac_dft_gold",
            "total_samples": len(gold),
            "columns": [smiles_col, target_col],
            "policy": "finite DFT gaps from validated QAC SMILES",
            **source_hashes,
            **identity_metadata,
        },
    )
    print(f"DFT gold table saved: {output_csv} ({len(gold)} rows, two columns)")
    return gold

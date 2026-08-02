"""QAC CID验证结果清洗器。"""

from pathlib import Path
from typing import Optional

import pandas as pd

from qac_gap.data.qac.pubchem_query import (
    STATUS_FOUND,
    STATUS_INVALID_INPUT,
    STATUS_NOT_FOUND,
)
from qac_gap.io.integrity import save_checksum


TERMINAL_STATUSES = {STATUS_FOUND, STATUS_NOT_FOUND, STATUS_INVALID_INPUT}


def clean_qac_dataset(
    csv_path: str,
    *,
    allow_incomplete: bool = False,
) -> Optional[str]:
    """仅保留明确FOUND且CID为正数的结构。

    查询错误默认会中止清洗，防止临时网络故障被永久解释为“不存在”。
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")

    df = pd.read_csv(path)
    required = {"SMILES", "cid"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"CID result is missing required columns: {missing}")
    if df["SMILES"].isna().any() or df["SMILES"].duplicated().any():
        raise ValueError("CID result must contain non-empty unique SMILES.")

    cid = pd.to_numeric(df["cid"], errors="coerce")
    if "pubchem_status" not in df.columns:
        status = pd.Series("", index=df.index, dtype=object)
        status = status.mask(cid > 0, STATUS_FOUND)
        status = status.mask(cid == 0, STATUS_NOT_FOUND)
        df["pubchem_status"] = status
    else:
        df["pubchem_status"] = (
            df["pubchem_status"].fillna("").astype(str).str.upper()
        )

    unresolved_mask = ~df["pubchem_status"].isin(TERMINAL_STATUSES)
    if unresolved_mask.any() and not allow_incomplete:
        raise RuntimeError(
            f"Cannot clean CID results: {int(unresolved_mask.sum())} rows have "
            "unresolved query status. Rerun Step 1 first."
        )

    found_mask = (df["pubchem_status"] == STATUS_FOUND) & (cid > 0)
    cleaned = df.loc[found_mask].copy()
    cleaned["cid"] = pd.to_numeric(cleaned["cid"], errors="raise").astype("int64")
    if cleaned["cid"].duplicated().any():
        duplicated = cleaned.loc[cleaned["cid"].duplicated(False), "cid"].unique()
        raise ValueError(
            "Multiple generated SMILES resolved to the same PubChem CID: "
            f"{duplicated[:10].tolist()}"
        )
    cleaned.reset_index(drop=True, inplace=True)

    output_path = path.with_name(path.stem + "_cleaned.csv")
    cleaned.to_csv(output_path, index=False)
    save_checksum(
        str(output_path),
        {
            "step": "cleaned",
            "source_file": path.name,
            "original_count": len(df),
            "cleaned_count": len(cleaned),
            "not_found_count": int(
                (df["pubchem_status"] == STATUS_NOT_FOUND).sum()
            ),
            "invalid_input_count": int(
                (df["pubchem_status"] == STATUS_INVALID_INPUT).sum()
            ),
            "unresolved_count": int(unresolved_mask.sum()),
            "policy": "pubchem_status == FOUND and cid > 0",
        },
    )
    print(f"Cleaned CID results: {len(df)} -> {len(cleaned)} rows")
    print(f"Saved: {output_path}")
    return str(output_path)

"""Step 2：按已验证CID查询PubChem属性，支持断点续查。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from tqdm import tqdm

from qac_gap.data.qac.pubchem_query import (
    PROPERTY_COLUMNS,
    fetch_pubchem_properties_by_cid,
)
from qac_gap.io.integrity import save_checksum


REQUEST_DELAY = 0.5
STATUS_COLUMNS = [
    "property_status",
    "property_error",
    "property_http_status",
    "property_attempts",
    "property_checked_at",
]
OUTPUT_COLUMNS = list(PROPERTY_COLUMNS.values()) + STATUS_COLUMNS


def _save_progress(df: pd.DataFrame, output_csv: str) -> None:
    complete = int((df["property_status"] == "COMPLETE").sum())
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    save_checksum(
        str(output_path),
        {
            "step": "properties_added",
            "total_compounds": len(df),
            "valid_cid_count": int(
                (pd.to_numeric(df["cid"], errors="coerce").fillna(0) > 0).sum()
            ),
            "complete_property_count": complete,
            "failed_property_count": len(df) - complete,
            "complete": complete == len(df),
        },
    )


def _resume_frame(input_df: pd.DataFrame, output_csv: str, resume: bool) -> pd.DataFrame:
    df = input_df.copy().reset_index(drop=True)
    for column in OUTPUT_COLUMNS:
        if column not in df.columns:
            df[column] = None

    output_path = Path(output_csv)
    if resume and output_path.exists():
        previous = pd.read_csv(output_path)
        if "SMILES" not in previous or previous["SMILES"].duplicated().any():
            raise ValueError("Existing property output has invalid SMILES keys.")
        if set(previous["SMILES"]) != set(df["SMILES"]):
            raise ValueError("Existing property output uses a different SMILES set.")
        previous = previous.set_index("SMILES")
        for column in OUTPUT_COLUMNS:
            if column in previous:
                df[column] = df["SMILES"].map(previous[column])
    # pandas 3不再允许把PubChem返回的字符串值写回自动推断的float列。
    # 属性表同时包含数值、文本和空值，恢复查询前统一保留为object。
    for column in OUTPUT_COLUMNS:
        df[column] = df[column].astype("object")
    df["property_status"] = (
        df["property_status"].fillna("").astype(str).str.upper()
    )
    return df


def step2_add_properties(
    input_csv: str,
    output_csv: Optional[str] = None,
    verbose: bool = True,
    *,
    resume: bool = True,
    checkpoint_every: int = 25,
    request_delay: float = REQUEST_DELAY,
    require_complete: bool = True,
    query_fn: Callable[..., dict] = fetch_pubchem_properties_by_cid,
) -> str:
    """直接按CID查询属性；查询失败会保存并在下次运行时重试。"""
    input_path = Path(input_csv)
    if output_csv is None:
        stem = input_path.stem.replace("_with_cid_cleaned", "")
        output_csv = str(input_path.with_name(stem + "_with_cid_with_props.csv"))
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive.")

    input_df = pd.read_csv(input_path)
    required = {"SMILES", "cid"}
    missing = sorted(required - set(input_df.columns))
    if missing:
        raise ValueError(f"Property input is missing required columns: {missing}")
    cid = pd.to_numeric(input_df["cid"], errors="coerce")
    if cid.isna().any() or (cid <= 0).any():
        raise ValueError("Property input must contain only positive validated CIDs.")
    if input_df["SMILES"].isna().any() or input_df["SMILES"].duplicated().any():
        raise ValueError("Property input SMILES must be non-empty and unique.")

    df = _resume_frame(input_df, output_csv, resume)
    pending = df.index[df["property_status"] != "COMPLETE"].tolist()
    if verbose:
        print("\n[Step 2] Fetching properties by validated CID")
        print(f"  Input rows: {len(df)}; pending/retry rows: {len(pending)}")

    since_save = 0
    try:
        for position, idx in enumerate(
            tqdm(pending, desc="Properties"), start=1
        ):
            try:
                result = query_fn(int(df.at[idx, "cid"]))
            except Exception as error:
                result = {
                    "property_status": "QUERY_ERROR",
                    "property_error": f"Unhandled property exception: {error}",
                }
            for column in OUTPUT_COLUMNS:
                df.at[idx, column] = result.get(column)
            since_save += 1
            if since_save >= checkpoint_every:
                _save_progress(df, output_csv)
                since_save = 0
            if request_delay > 0 and position < len(pending):
                time.sleep(request_delay)
    except KeyboardInterrupt:
        _save_progress(df, output_csv)
        raise

    _save_progress(df, output_csv)
    incomplete = int((df["property_status"] != "COMPLETE").sum())
    if verbose:
        print(f"  Complete properties: {len(df) - incomplete}/{len(df)}")
        print(f"  Saved: {output_csv}")
    if require_complete and incomplete:
        raise RuntimeError(
            f"Property query has {incomplete} incomplete rows. "
            "Rerun the same command to resume them."
        )
    return output_csv

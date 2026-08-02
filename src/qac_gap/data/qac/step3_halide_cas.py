"""Step 3：可恢复的卤化盐CAS查询。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from tqdm import tqdm

from qac_gap.data.qac.cas_query import add_halide_to_smiles, query_cas_numbers
from qac_gap.data.qac.pubchem_query import STATUS_FOUND, STATUS_NOT_FOUND
from qac_gap.io.integrity import save_checksum


REQUEST_DELAY = 0.5
HALIDE_NAMES = {"Cl": "Chloride", "Br": "Bromide", "I": "Iodide", "F": "Fluoride"}
TERMINAL_CAS_STATUSES = {STATUS_FOUND, STATUS_NOT_FOUND}


def _columns_for(name: str) -> list[str]:
    return [
        f"{name}_CAS",
        f"{name}_CAS_status",
        f"{name}_CAS_error",
        f"{name}_CAS_http_status",
        f"{name}_CAS_attempts",
        f"{name}_CAS_discarded_numeric_synonyms",
    ]


def _save_progress(df: pd.DataFrame, output_csv: str) -> None:
    status_columns = [f"{name}_CAS_status" for name in HALIDE_NAMES.values()]
    complete_mask = pd.Series(True, index=df.index)
    for column in status_columns:
        complete_mask &= df[column].isin(TERMINAL_CAS_STATUSES)
    discarded_columns = [
        f"{name}_CAS_discarded_numeric_synonyms" for name in HALIDE_NAMES.values()
    ]
    discarded = sum(
        pd.to_numeric(df[column], errors="coerce").fillna(0).sum()
        for column in discarded_columns
    )
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    save_checksum(
        str(output_path),
        {
            "step": "halide_cas_added",
            "total_compounds": len(df),
            "complete_rows": int(complete_mask.sum()),
            "incomplete_rows": int((~complete_mask).sum()),
            "discarded_invalid_numeric_synonyms": int(discarded),
            "cas_validation": "format_and_checksum",
            "complete": bool(complete_mask.all()),
        },
    )


def _resume_frame(input_df: pd.DataFrame, output_csv: str, resume: bool) -> pd.DataFrame:
    df = input_df.copy().reset_index(drop=True)
    all_columns = [column for name in HALIDE_NAMES.values() for column in _columns_for(name)]
    for column in all_columns:
        if column not in df:
            df[column] = None

    output_path = Path(output_csv)
    if resume and output_path.exists():
        previous = pd.read_csv(output_path)
        if "SMILES" not in previous or previous["SMILES"].duplicated().any():
            raise ValueError("Existing CAS output has invalid SMILES keys.")
        if set(previous["SMILES"]) != set(df["SMILES"]):
            raise ValueError("Existing CAS output uses a different SMILES set.")
        previous = previous.set_index("SMILES")
        for column in all_columns:
            if column in previous:
                df[column] = df["SMILES"].map(previous[column])
    for name in HALIDE_NAMES.values():
        column = f"{name}_CAS_status"
        df[column] = df[column].fillna("").astype(str).str.upper()
    return df


def step3_query_halide_cas(
    input_csv: str,
    output_csv: Optional[str] = None,
    verbose: bool = True,
    *,
    resume: bool = True,
    checkpoint_every: int = 10,
    request_delay: float = REQUEST_DELAY,
    require_complete: bool = True,
    query_fn: Callable[..., dict] = query_cas_numbers,
) -> str:
    """查询四种卤化盐CAS；失败单元格会在下次运行时继续查询。"""
    input_path = Path(input_csv)
    if output_csv is None:
        stem = input_path.stem
        for suffix in ("_with_cid_with_props", "_with_cid_cleaned", "_with_props"):
            stem = stem.replace(suffix, "")
        output_csv = str(input_path.with_name(stem + "_with_cid_with_cas.csv"))
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive.")

    input_df = pd.read_csv(input_path)
    required = {"SMILES", "cid"}
    missing = sorted(required - set(input_df.columns))
    if missing:
        raise ValueError(f"CAS input is missing required columns: {missing}")
    cid = pd.to_numeric(input_df["cid"], errors="coerce")
    if cid.isna().any() or (cid <= 0).any():
        raise ValueError("CAS input must contain only positive validated CIDs.")
    if input_df["SMILES"].isna().any() or input_df["SMILES"].duplicated().any():
        raise ValueError("CAS input SMILES must be non-empty and unique.")

    df = _resume_frame(input_df, output_csv, resume)
    pending = []
    for idx in df.index:
        for halide, name in HALIDE_NAMES.items():
            if df.at[idx, f"{name}_CAS_status"] not in TERMINAL_CAS_STATUSES:
                pending.append((idx, halide, name))
    if verbose:
        print("\n[Step 3] Querying validated halide CAS numbers")
        print(f"  Compounds: {len(df)}; pending/retry salt queries: {len(pending)}")

    rows_since_save = 0
    last_idx = None
    try:
        for position, (idx, halide, name) in enumerate(
            tqdm(pending, desc="Halide CAS"), start=1
        ):
            salt_smiles = add_halide_to_smiles(df.at[idx, "SMILES"], halide)
            try:
                result = query_fn(salt_smiles)
            except Exception as error:
                result = {
                    "cas_numbers": "",
                    "cas_status": "QUERY_ERROR",
                    "cas_error": f"Unhandled CAS exception: {error}",
                }
            df.at[idx, f"{name}_CAS"] = result.get("cas_numbers", "")
            df.at[idx, f"{name}_CAS_status"] = result.get("cas_status")
            df.at[idx, f"{name}_CAS_error"] = result.get("cas_error")
            df.at[idx, f"{name}_CAS_http_status"] = result.get("cas_http_status")
            df.at[idx, f"{name}_CAS_attempts"] = result.get("cas_attempts")
            df.at[idx, f"{name}_CAS_discarded_numeric_synonyms"] = result.get(
                "discarded_numeric_synonyms", 0
            )
            if last_idx is not None and idx != last_idx:
                rows_since_save += 1
            last_idx = idx
            if rows_since_save >= checkpoint_every:
                _save_progress(df, output_csv)
                rows_since_save = 0
            if request_delay > 0 and position < len(pending):
                time.sleep(request_delay)
    except KeyboardInterrupt:
        _save_progress(df, output_csv)
        raise

    _save_progress(df, output_csv)
    incomplete = 0
    for name in HALIDE_NAMES.values():
        incomplete += int(
            (~df[f"{name}_CAS_status"].isin(TERMINAL_CAS_STATUSES)).sum()
        )
    if verbose:
        print(f"  Incomplete salt queries: {incomplete}")
        print(f"  Saved: {output_csv}")
    if require_complete and incomplete:
        raise RuntimeError(
            f"CAS query has {incomplete} incomplete salt queries. "
            "Rerun the same command to resume them."
        )
    return output_csv

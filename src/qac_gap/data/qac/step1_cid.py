"""Step 1：可恢复的PubChem CID验证。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from tqdm import tqdm

from qac_gap.data.qac.pubchem_query import (
    STATUS_FOUND,
    STATUS_INVALID_INPUT,
    STATUS_NOT_FOUND,
    STATUS_QUERY_ERROR,
    query_pubchem_cid,
)
from qac_gap.io.integrity import save_checksum


REQUEST_DELAY = 0.5
RESULT_COLUMNS = [
    "cid",
    "pubchem_status",
    "pubchem_error",
    "pubchem_http_status",
    "pubchem_attempts",
    "pubchem_checked_at",
]
TERMINAL_STATUSES = {STATUS_FOUND, STATUS_NOT_FOUND, STATUS_INVALID_INPUT}


def _save_progress(df: pd.DataFrame, output_csv: str) -> None:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid = int((pd.to_numeric(df["cid"], errors="coerce").fillna(0) > 0).sum())
    unresolved = int((~df["pubchem_status"].isin(TERMINAL_STATUSES)).sum())
    metadata = {
        "step": "cid_validation",
        "total_compounds": len(df),
        "valid_cid_count": valid,
        "not_found_count": int((df["pubchem_status"] == STATUS_NOT_FOUND).sum()),
        "invalid_input_count": int(
            (df["pubchem_status"] == STATUS_INVALID_INPUT).sum()
        ),
        "unresolved_query_count": unresolved,
        "complete": unresolved == 0,
    }
    df.to_csv(output_path, index=False)
    save_checksum(str(output_path), metadata)


def _prepare_resume_frame(
    input_df: pd.DataFrame,
    output_csv: str,
    resume: bool,
) -> pd.DataFrame:
    """恢复已完成状态，并兼容旧版只有cid列的中间文件。"""
    df = input_df.copy().reset_index(drop=True)
    for column in RESULT_COLUMNS:
        if column not in df.columns:
            df[column] = None

    output_path = Path(output_csv)
    if resume and output_path.exists():
        previous = pd.read_csv(output_path)
        if "SMILES" not in previous.columns or previous["SMILES"].duplicated().any():
            raise ValueError("Existing CID output has invalid or duplicate SMILES keys.")
        if set(previous["SMILES"]) != set(df["SMILES"]):
            raise ValueError(
                "Existing CID output was created from a different SMILES set. "
                "Use a new output path or disable resume."
            )
        previous = previous.set_index("SMILES")
        for column in RESULT_COLUMNS:
            if column in previous.columns:
                df[column] = df["SMILES"].map(previous[column])

    cid_values = pd.to_numeric(df["cid"], errors="coerce")
    status = df["pubchem_status"].fillna("").astype(str).str.upper()
    # 兼容旧文件：正CID=FOUND，CID 0=NOT_FOUND，空CID保留为待查询。
    status = status.where(status != "NAN", "")
    status = status.mask((status == "") & (cid_values > 0), STATUS_FOUND)
    status = status.mask((status == "") & (cid_values == 0), STATUS_NOT_FOUND)
    df["pubchem_status"] = status
    df.loc[df["pubchem_status"] == STATUS_NOT_FOUND, "cid"] = None
    return df


def step1_validate_cid(
    input_csv: str,
    output_csv: Optional[str] = None,
    verbose: bool = True,
    *,
    resume: bool = True,
    checkpoint_every: int = 50,
    request_delay: float = REQUEST_DELAY,
    require_complete: bool = True,
    max_workers: int = 1,
    query_fn: Callable[..., dict] = query_pubchem_cid,
) -> str:
    """查询CID并保存逐行状态；网络错误不会被当作NOT_FOUND。"""
    input_path = Path(input_csv)
    if output_csv is None:
        output_csv = str(input_path.with_name(input_path.stem + "_with_cid.csv"))
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive.")
    if max_workers <= 0:
        raise ValueError("max_workers must be positive.")
    if request_delay < 0:
        raise ValueError("request_delay cannot be negative.")

    input_df = pd.read_csv(input_path)
    required = {"SMILES"}
    missing = sorted(required - set(input_df.columns))
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")
    if input_df["SMILES"].isna().any() or input_df["SMILES"].duplicated().any():
        raise ValueError("Input SMILES must be non-empty and unique.")

    df = _prepare_resume_frame(input_df, output_csv, resume)
    pending_indices = df.index[~df["pubchem_status"].isin(TERMINAL_STATUSES)].tolist()
    if verbose:
        print("\n[Step 1] Validating PubChem CID")
        print(f"  Input rows: {len(df)}; pending/retry rows: {len(pending_indices)}")

    def query_one(idx: int) -> tuple[int, dict]:
        smiles = df.at[idx, "SMILES"]
        try:
            result = query_fn(smiles)
        except Exception as error:
            result = {
                "cid": None,
                "pubchem_status": STATUS_QUERY_ERROR,
                "pubchem_error": f"Unhandled query exception: {error}",
                "pubchem_http_status": None,
                "pubchem_attempts": 0,
                "pubchem_checked_at": None,
            }
        return idx, result

    def record_result(idx: int, result: dict) -> None:
        for column in RESULT_COLUMNS:
            df.at[idx, column] = result.get(column)

    completed_since_save = 0
    try:
        if max_workers == 1:
            for position, idx in enumerate(
                tqdm(pending_indices, desc="CID Validation"), start=1
            ):
                result_idx, result = query_one(idx)
                record_result(result_idx, result)
                completed_since_save += 1
                if completed_since_save >= checkpoint_every:
                    _save_progress(df, output_csv)
                    completed_since_save = 0
                if request_delay > 0 and position < len(pending_indices):
                    time.sleep(request_delay)
        else:
            # Limit the global request start rate while overlapping network
            # waiting time. Results are always written back by original row
            # index, so concurrency cannot reorder the generated dataset.
            start_lock = Lock()
            last_started = [0.0]

            def rate_limited_query(idx: int) -> tuple[int, dict]:
                with start_lock:
                    wait = request_delay - (time.monotonic() - last_started[0])
                    if wait > 0:
                        time.sleep(wait)
                    last_started[0] = time.monotonic()
                return query_one(idx)

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(rate_limited_query, idx)
                    for idx in pending_indices
                ]
                for future in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="CID Validation",
                ):
                    result_idx, result = future.result()
                    record_result(result_idx, result)
                    completed_since_save += 1
                    if completed_since_save >= checkpoint_every:
                        _save_progress(df, output_csv)
                        completed_since_save = 0
    except KeyboardInterrupt:
        _save_progress(df, output_csv)
        raise

    _save_progress(df, output_csv)
    cid_numeric = pd.to_numeric(df["cid"], errors="coerce").fillna(0)
    valid_count = int((cid_numeric > 0).sum())
    unresolved = df.loc[
        ~df["pubchem_status"].isin(TERMINAL_STATUSES),
        ["SMILES", "pubchem_status", "pubchem_error"],
    ]
    if verbose:
        print(f"  Valid positive CIDs: {valid_count}/{len(df)}")
        print(f"  Unresolved query rows: {len(unresolved)}")
        print(f"  Saved: {output_csv}")
    if require_complete and not unresolved.empty:
        raise RuntimeError(
            f"CID validation has {len(unresolved)} unresolved query errors. "
            "Rerun the same command to resume them; cleaner was not started."
        )
    return output_csv

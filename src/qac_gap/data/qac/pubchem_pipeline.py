"""一致的QAC PubChem验证流水线：CID → 清洗 → 属性 → CAS。"""

from pathlib import Path

from qac_gap.data.qac.cleaner import clean_qac_dataset
from qac_gap.data.qac.step1_cid import step1_validate_cid
from qac_gap.data.qac.step2_properties import step2_add_properties
from qac_gap.data.qac.step3_halide_cas import step3_query_halide_cas


def run_full_validation_pipeline(
    input_csv: str,
    get_properties: bool = True,
    get_halide_cas: bool = True,
    verbose: bool = True,
) -> str:
    """运行可恢复验证流程；任何网络错误都会在清洗前中止。"""
    input_path = Path(input_csv)
    stem = input_path.stem

    cid_csv = str(input_path.with_name(stem + "_with_cid.csv"))
    step1_validate_cid(
        input_csv,
        cid_csv,
        verbose=verbose,
        resume=True,
        require_complete=True,
    )

    # cleaner只接受FOUND且正CID；不会把QUERY_ERROR当成NOT_FOUND。
    cleaned_csv = clean_qac_dataset(cid_csv)
    current_csv = cleaned_csv

    if get_properties:
        props_csv = str(input_path.with_name(stem + "_with_cid_with_props.csv"))
        current_csv = step2_add_properties(
            cleaned_csv,
            props_csv,
            verbose=verbose,
            resume=True,
            require_complete=True,
        )

    if get_halide_cas:
        cas_csv = str(input_path.with_name(stem + "_with_cid_with_cas.csv"))
        current_csv = step3_query_halide_cas(
            current_csv,
            cas_csv,
            verbose=verbose,
            resume=True,
            require_complete=True,
        )

    if verbose:
        print(f"\n[OK] Validation pipeline complete: {current_csv}")
        print(f"     Cleaned candidate table: {cleaned_csv}")
    return current_csv

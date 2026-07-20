"""按 SMILES 一对一合并 QAC 基表与 gap 预测结果。"""

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
QAC_DIR = DATA_DIR / "qac"
MODEL_DIR = PROJECT_ROOT / "models"

DEFAULT_BASE_CSV = QAC_DIR / "dataset_qac_c20_with_cid_with_cas.csv"
DEFAULT_GAP_CSV = MODEL_DIR / "qac_c20_gap.csv"
DEFAULT_OUTPUT_CSV = DATA_DIR / "qac_results.csv"
DEFAULT_UNMATCHED_CSV = DATA_DIR / "qac_results_unmatched.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-csv", type=Path, default=DEFAULT_BASE_CSV)
    parser.add_argument("--gap-csv", type=Path, default=DEFAULT_GAP_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument(
        "--unmatched-csv",
        type=Path,
        default=DEFAULT_UNMATCHED_CSV,
        help="保存基表中没有 gap 记录的候选，便于追溯漏项。",
    )
    return parser.parse_args()


def _load_csv(path: Path, required_columns: set[str], label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")
    dataframe = pd.read_csv(path)
    missing = sorted(required_columns - set(dataframe.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")
    if dataframe["SMILES"].isna().any():
        raise ValueError(f"{label} contains empty SMILES values.")
    duplicated = dataframe.loc[dataframe["SMILES"].duplicated(False), "SMILES"]
    if not duplicated.empty:
        examples = duplicated.drop_duplicates().head(5).tolist()
        raise ValueError(
            f"{label} contains duplicate SMILES ({duplicated.nunique()} unique keys), "
            f"for example: {examples}"
        )
    return dataframe


def load_datasets(base_path: Path, gap_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """加载数据并验证合并键和必需列。"""
    base_df = _load_csv(base_path, {"SMILES"}, "Base dataset")
    gap_df = _load_csv(
        gap_path, {"SMILES", "gap", "predicted_gap"}, "Gap results"
    )
    print(f"Base dataset: {len(base_df)} rows")
    print(f"Gap results: {len(gap_df)} rows")
    return base_df, gap_df


def merge_datasets(
    base_df: pd.DataFrame, gap_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """执行一对一左连接，并分别返回漏匹配和基表外记录。"""
    prediction_columns = [
        "SMILES",
        "gap",
        "predicted_gap",
        "mol_weight",
        "num_rotatable_bonds",
        "bertz_ct",
        "conformer_status",
        "prediction_status",
    ]
    gap_subset = gap_df[
        [column for column in prediction_columns if column in gap_df.columns]
    ].copy()
    merged = base_df.merge(
        gap_subset,
        on="SMILES",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched_base = merged.loc[merged["_merge"] == "left_only", base_df.columns]
    extra_gap = gap_subset.loc[~gap_subset["SMILES"].isin(base_df["SMILES"])]
    matched_keys = int((merged["_merge"] == "both").sum())
    available_predictions = int(merged["predicted_gap"].notna().sum())
    merged = merged.drop(columns="_merge")

    print(f"Matched SMILES keys: {matched_keys}")
    print(f"Rows with numeric predictions: {available_predictions}")
    print(f"Base rows without a gap record: {len(unmatched_base)}")
    print(f"Gap rows outside the base dataset: {len(extra_gap)}")
    return merged, unmatched_base, extra_gap


def save_results(
    merged: pd.DataFrame,
    unmatched_base: pd.DataFrame,
    output_path: Path,
    unmatched_path: Path,
) -> None:
    """保存合并结果和基表漏匹配清单。"""
    output_path.parent.mkdir(exist_ok=True, parents=True)
    unmatched_path.parent.mkdir(exist_ok=True, parents=True)
    merged.to_csv(output_path, index=False)
    unmatched_base.to_csv(unmatched_path, index=False)
    print(f"Merged output: {output_path} ({len(merged)} rows)")
    print(f"Unmatched report: {unmatched_path} ({len(unmatched_base)} rows)")


def main() -> int:
    args = parse_args()
    try:
        base_df, gap_df = load_datasets(args.base_csv, args.gap_csv)
        merged, unmatched_base, extra_gap = merge_datasets(base_df, gap_df)
        save_results(merged, unmatched_base, args.output_csv, args.unmatched_csv)
        if not extra_gap.empty:
            print(
                "Warning: gap results contain SMILES absent from the base dataset; "
                "they were not added to the left-joined output.",
                file=sys.stderr,
            )
        return 0
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

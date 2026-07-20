"""QAC结构枚举与PubChem验证交互式工作流。"""

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src import QACGenerator, print_statistics, save_compounds_to_csv
from src.data.qac.cleaner import clean_qac_dataset
from src.data.qac.pubchem_pipeline import run_full_validation_pipeline
from src.data.qac.step1_cid import step1_validate_cid
from src.data.qac.step2_properties import step2_add_properties
from src.data.qac.step3_halide_cas import step3_query_halide_cas
from src.io.integrity import check_data_integrity
from src.path import QAC_DIR


def cleaned_path_for(cid_csv: str | Path) -> str:
    path = Path(cid_csv)
    return str(path.with_name(path.stem + "_cleaned.csv"))


def generate_qac_compounds() -> str:
    """枚举预定义烷基片段空间中的QAC阳离子。"""
    while True:
        try:
            max_carbons = int(input("Input max carbon atoms (recommended 4-20): "))
            if max_carbons < 4:
                print("QAC requires at least four carbon atoms.")
                continue
            break
        except ValueError:
            print("Please enter an integer.")

    filename = str(QAC_DIR / f"dataset_qac_c{max_carbons}.csv")
    if check_data_integrity(filename, verbose=True):
        regenerate = input("Regenerate the verified existing file? (y/n): ").lower()
        if regenerate != "y":
            return filename

    generator = QACGenerator(max_carbons)
    compounds, distribution = generator.generate_compounds()
    print_statistics(compounds, distribution)
    save_compounds_to_csv(compounds, filename, max_carbons)
    return filename


def _input_path(default_path: Path) -> str:
    value = input(f"Input CSV path (default: {default_path}): ").strip()
    return value or str(default_path)


def run_pubchem_validation() -> str | None:
    """运行完整流程或单独恢复某一网络查询步骤。"""
    print("\nModes:")
    print("  a. Full pipeline: CID -> clean -> properties -> halide CAS")
    print("  1. CID validation only (resumable)")
    print("  c. Clean completed CID results")
    print("  2. Property query by validated CID (resumable)")
    print("  3. Halide CAS query with checksum validation (resumable)")
    mode = input("Choice (a/1/c/2/3): ").strip().lower()
    if mode not in {"a", "1", "c", "2", "3"}:
        print("Invalid choice.")
        return None

    try:
        if mode == "a":
            input_csv = _input_path(QAC_DIR / "dataset_qac_c20.csv")
            return run_full_validation_pipeline(input_csv)

        if mode == "1":
            input_csv = _input_path(QAC_DIR / "dataset_qac_c20.csv")
            output_csv = str(Path(input_csv).with_name(Path(input_csv).stem + "_with_cid.csv"))
            result = step1_validate_cid(input_csv, output_csv, resume=True)
            if input("Clean completed FOUND rows now? (y/n): ").lower() == "y":
                clean_qac_dataset(result)
            return result

        if mode == "c":
            cid_csv = _input_path(QAC_DIR / "dataset_qac_c20_with_cid.csv")
            return clean_qac_dataset(cid_csv)

        if mode == "2":
            cleaned_csv = _input_path(
                QAC_DIR / "dataset_qac_c20_with_cid_cleaned.csv"
            )
            path = Path(cleaned_csv)
            base_stem = path.stem.replace("_with_cid_cleaned", "")
            output_csv = str(path.with_name(base_stem + "_with_cid_with_props.csv"))
            return step2_add_properties(cleaned_csv, output_csv, resume=True)

        props_csv = _input_path(QAC_DIR / "dataset_qac_c20_with_cid_with_props.csv")
        path = Path(props_csv)
        base_stem = path.stem.replace("_with_cid_with_props", "")
        output_csv = str(path.with_name(base_stem + "_with_cid_with_cas.csv"))
        return step3_query_halide_cas(props_csv, output_csv, resume=True)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"[ERROR] {error}")
        return None


def main() -> None:
    QAC_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        print("\nQAC Dataset Workflow")
        print("1. Generate QAC candidates")
        print("2. Run/resume PubChem validation")
        print("0. Exit")
        choice = input("Choice: ").strip()
        if choice == "0":
            return
        if choice == "1":
            generate_qac_compounds()
        elif choice == "2":
            run_pubchem_validation()
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()

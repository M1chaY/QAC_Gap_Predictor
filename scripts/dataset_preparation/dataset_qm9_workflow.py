"""Build the curated QM9 CSV and model-ready joblib reproducibly."""

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src import prepare_qm9_training_data
from src.path import DATA_DIR, QM9_DIR


def main():
    report = prepare_qm9_training_data(
        qm9_dir=QM9_DIR,
        output_csv=DATA_DIR / "qm9.csv",
        output_joblib=DATA_DIR / "qm9_prepared.joblib",
        report_path=DATA_DIR / "qm9_curation_report.json",
        rejected_path=DATA_DIR / "qm9_rejected.csv",
    )
    print("\nQM9 preparation completed")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

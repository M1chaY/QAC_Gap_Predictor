"""Build the curated QM9 CSV and model-ready joblib reproducibly."""

import json
from qac_gap.data.qm9.pipeline import prepare_qm9_training_data
from qac_gap.paths import DATA_DIR, QM9_DIR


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

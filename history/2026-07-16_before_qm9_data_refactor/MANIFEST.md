# 2026-07-16 data archive manifest

This directory preserves all derived data that existed before the QM9 curation refactor. No model files or model-training scripts were moved or modified as part of the archive operation.

## Scope

- Archived derived data files: 388
- Archived payload size: 16,564,081 bytes
- Preserved original QAC inputs in the active `data/qac/` directory:
  - `qac_gap.xlsx` — SHA-256 `d1c92ff00cec072a826a0fa590b47009297020c44f958abc6564232a55085c1f`
  - `dataset_qac_c20.csv` — SHA-256 `3e85bc65e1778e78d2e7a05e845f98156eae2c360572f721716382e0e9611e44`

The archive retains the original relative layout under `data/`, including the old QM9 CSV/joblib, QAC derived tables, checksums, plot, QAC joblib, and generated MOL files.

## Key archived QM9 artifacts

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `data/qm9.csv` | 2,267,785 | `cdddc9ddd5f2654892849e0c60f55bf8fa508111f2e54056f9cbc34a9b9ce0d6` |
| `data/qm9_prepared.joblib` | 11,942,350 | `58d1f459fbf273c282afdc5b756d9f634395e49c36223bce2c4cef499149a04f` |

## Comparison outputs

- `qm9_training_data_comparison.md` — human-readable old/new comparison
- `qm9_training_data_comparison.json` — machine-readable metrics and integrity checks

The current QM9 raw source is under active `data/qm9/raw/`; it was freshly downloaded by PyG during the reproducible rebuild and therefore was not part of this pre-refactor archive.

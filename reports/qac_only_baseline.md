# QAC-only random-initialization baseline

Date: 2026-08-08
Release: `Ver 5.1.0`

## Controlled design

- Configuration: `configs/qac_only_baseline.json`.
- Entry point: `scripts/models/qac_only_baseline.py`.
- Comparison-model validation:
  `scripts/models/qac_only_baseline_validation.py`.
- Data: the same 100 development molecules and fixed 24-molecule Test manifest
  used by the formal pretrained-transfer run.
- Seeds: `42, 123, 456, 789, 2024`.
- Training: exactly 1,000 optimizer steps per seed, batch size 8, AdamW,
  learning rate 0.0003, weight decay 0.0001, MAE/L1 loss.
- Matching controls: the same architecture, output-bias calibration,
  full-model trainability, and fixed BatchNorm running statistics.
- Only intended difference: every parameter is randomly initialized. The QM9
  checkpoint is hash-verified and read for model-schema metadata only; no
  pretrained parameter value is loaded.
- Test isolation: the fixed Test loader was constructed only after all five
  training-only checkpoints and histories passed the gate. The evaluation
  record status is `TEST_EVALUATION_COMPLETED_ONCE`.

## Fixed-Test results

| Metric | mean ± sample SD | min | max |
| --- | ---: | ---: | ---: |
| R2 | 0.655138 ± 0.040816 | 0.611995 | 0.718957 |
| MAE (eV) | 0.331892 ± 0.019044 | 0.299964 | 0.351086 |
| RMSE (eV) | 0.405468 ± 0.024569 | 0.366570 | 0.430715 |

| Seed | R2 | MAE (eV) | RMSE (eV) |
| ---: | ---: | ---: | ---: |
| 42 | 0.718957 | 0.299964 | 0.366570 |
| 123 | 0.641178 | 0.351086 | 0.414200 |
| 456 | 0.667780 | 0.333885 | 0.398551 |
| 789 | 0.611995 | 0.336482 | 0.430715 |
| 2024 | 0.635780 | 0.338041 | 0.417304 |

## Direct comparison

| Metric | pretrained transfer | QAC-only | QAC-only minus transfer |
| --- | ---: | ---: | ---: |
| R2 | 0.900996 ± 0.021998 | 0.655138 ± 0.040816 | -0.245858 |
| MAE (eV) | 0.168705 ± 0.022139 | 0.331892 ± 0.019044 | +0.163187 |
| RMSE (eV) | 0.216531 ± 0.023728 | 0.405468 ± 0.024569 | +0.188936 |

The paired transfer-minus-QAC-only R2 difference is
`0.245858 ± 0.053302`. The paired QAC-only-minus-transfer differences are
`0.163187 ± 0.031135 eV` for MAE and `0.188936 ± 0.040554 eV` for RMSE
(mean ± sample SD across matched seeds). Thus, pretrained transfer reduces the
mean MAE by 49.17% and mean RMSE by 46.60% relative to the QAC-only baseline.
The transfer model is better on every matched seed for all three metrics.

## Versioned records

- Checkpoints: `models/qac_only_baseline/qac_only_seed_<seed>.pt`.
- Training histories: `outputs/qac_only_baseline/training_history_seed_<seed>.csv`.
- Gate and one-time Test records: `test_gate_record.json` and
  `test_evaluation_record.json`.
- Per-seed Test metrics and predictions:
  `locked_test_metrics_by_seed.csv` and
  `locked_test_predictions_seed_<seed>.csv`.
- Machine-readable summary: `baseline_summary.json`.

Input SHA-256 fingerprints:

- QAC dataset:
  `7e89920778a50abd254afc0373bf0ba4713d497ab10346b58f3da6688bf172de`.
- Architecture reference:
  `444a8b5ea99e660f8328b97dc8d099d5ca4aab00fe304f80e0d1389a09b46a35`.
- Fixed Test manifest:
  `8e5cf7aa189f86d2e189de50213464154c5b251cf49f3fd47ac974c49edd9f30`.

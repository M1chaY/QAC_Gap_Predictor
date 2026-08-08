# QAC-only random-initialization baseline

- Protocol: qac_only_random_initialization_v1
- Seeds: [42, 123, 456, 789, 2024]
- Data: the same 100 development molecules and fixed 24-molecule Test set.
- Training: the same architecture, full-model optimization, batch size 8,
  AdamW settings, MAE loss, fixed BatchNorm statistics, and exactly 1000 steps.
- Only intended difference: all model parameters start from random initialization;
  the QM9 checkpoint supplies architecture metadata only and no parameter values.
- Reported SD is the five-seed sample standard deviation (ddof=1).

## Fixed-Test metrics

| metric | mean +/- SD | min | max |
| --- | ---: | ---: | ---: |
| R2 | 0.655138 +/- 0.040816 | 0.611995 | 0.718957 |
| MAE (eV) | 0.331892 +/- 0.019044 | 0.299964 | 0.351086 |
| RMSE (eV) | 0.405468 +/- 0.024569 | 0.366570 | 0.430715 |

## Per-seed metrics

| seed | R2 | MAE (eV) | RMSE (eV) |
| ---: | ---: | ---: | ---: |
| 42 | 0.718957 | 0.299964 | 0.366570 |
| 123 | 0.641178 | 0.351086 | 0.414200 |
| 456 | 0.667780 | 0.333885 | 0.398551 |
| 789 | 0.611995 | 0.336482 | 0.430715 |
| 2024 | 0.635780 | 0.338041 | 0.417304 |

## Comparison with the formal pretrained-transfer run

| metric | QAC-only mean | transfer mean | QAC-only minus transfer |
| --- | ---: | ---: | ---: |
| R2 | 0.655138 | 0.900996 | -0.245858 |
| MAE (eV) | 0.331892 | 0.168705 | +0.163187 |
| RMSE (eV) | 0.405468 | 0.216531 | +0.188936 |

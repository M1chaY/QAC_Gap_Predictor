# QAC fine-tuning report

## Protocol

- Configuration: `configs/qac_finetune.json`.
- Seeds: `42, 123, 456, 789, 2024`.
- Data: 100 development molecules and a fixed 24-molecule Test manifest.
- Training: exactly 1,000 optimizer steps per seed, batch size 8, AdamW,
  learning rate 0.0003, weight decay 0.0001, MAE loss.
- Initialization: preserve the pretrained GAT encoder and its BatchNorm state;
  initialize a new MLP/BatchNorm/output prediction head.
- Optimization: all model parameters are trainable; BatchNorm running
  statistics remain fixed during training.
- Test isolation: Test is excluded from training, calibration, and selection;
  evaluation starts only after all five checkpoint records pass the protocol
  gate.

## Fixed-Test results

| Metric | mean ± sample SD | min | max | Threshold | Pass |
| --- | ---: | ---: | ---: | --- | --- |
| R2 | 0.900996 ± 0.021998 | 0.868312 | 0.923934 | > 0.8 | Yes |
| MAE (eV) | 0.168705 ± 0.022139 | 0.146289 | 0.197458 | < 0.25 | Yes |
| RMSE (eV) | 0.216531 ± 0.023728 | 0.190706 | 0.250925 | < 0.3 | Yes |

| Seed | R2 | MAE (eV) | RMSE (eV) |
| ---: | ---: | ---: | ---: |
| 42 | 0.890355 | 0.186884 | 0.228963 |
| 123 | 0.868312 | 0.197458 | 0.250925 |
| 456 | 0.908016 | 0.156895 | 0.209714 |
| 789 | 0.923934 | 0.146289 | 0.190706 |
| 2024 | 0.914363 | 0.155997 | 0.202349 |

## Candidate ranking stability

The five checkpoints each predict 378 QAC candidates. Ranking is restricted to
185 candidates with XLogP <= 5, ordered by predicted gap and then SMILES.

| Candidate | XLogP | Gap mean ± SD (eV) | Rank mean ± SD | Range | Top5 frequency |
| --- | ---: | ---: | ---: | ---: | ---: |
| N6111 | 2.60 | 6.531702 ± 0.063475 | 16.80 ± 1.92 | 15-20 | 0% |
| N8111 | 4.20 | 6.315157 ± 0.080948 | 4.80 ± 0.45 | 4-5 | 100% |
| N9111 | 5.00 | 6.032278 ± 0.100768 | 1.00 ± 0.00 | 1-1 | 100% |

The five versioned checkpoints are in `models/qac_finetune/`; training tables,
fixed-Test records, and prediction outputs are in `outputs/qac_finetune/`.

## Input fingerprints

- Dataset: `7e89920778a50abd254afc0373bf0ba4713d497ab10346b58f3da6688bf172de`
- QM9 checkpoint: `444a8b5ea99e660f8328b97dc8d099d5ca4aab00fe304f80e0d1389a09b46a35`
- Test manifest: `8e5cf7aa189f86d2e189de50213464154c5b251cf49f3fd47ac974c49edd9f30`
- Candidate CSV: `e797f5a8643c0b4108d05b88a3153d2af2cd0e2c4bda384faa1092e8862f8e4a`
- Gold-label XLSX: `d1c92ff00cec072a826a0fa590b47009297020c44f958abc6564232a55085c1f`
- Property CSV: `4c9fea7eb6869003c2a79d32fa35844be4a09ba5a24dadb41c2c9db4a8ada732`

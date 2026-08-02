# QM9 pretraining report

## Data and selection

- Prepared molecules: 28,790 unique molecular identities.
- Split: 20,153 train / 4,318 validation / 4,319 Test.
- Features: 9 node, 1 edge, and 3 global features.
- Dataset SHA-256: `5a9b67eb1b03def8a1714740d57bba00803e853874890041e0e88027c79c22ec`.
- Hyperparameter search: 200 Optuna trials; 64 completed and 136 pruned.
- Model selection used validation MAE. Test was evaluated after selection.

## Selected model

| Setting | Value |
| --- | --- |
| GAT dimensions | 48 -> 128 -> 128 |
| MLP dimensions | 80 -> 16 -> 112 |
| Attention heads | 8 |
| Dropout | 0.1 |
| Learning rate | 0.0031079033694069694 |
| Weight decay | 1.4412619866456982e-05 |
| Parameters | 49,617 |

The final training run stopped after epoch 246 and restored the validation-best
checkpoint from epoch 196.

## Restored-best checkpoint metrics

| Split | R2 | MAE (eV) | RMSE (eV) |
| --- | ---: | ---: | ---: |
| Train | 0.975964 | 0.126873 | 0.181220 |
| Validation | 0.971443 | 0.142072 | 0.195910 |
| Test | 0.969193 | 0.143024 | 0.203046 |

Reproduction inputs are `configs/qm9_pretrain.json`,
`data/qm9_prepared.joblib`, and `scripts/models/qm9_pretrain.py`. The selected
checkpoint is versioned as `models/qm9_pretrained.pt`; new run data is written
to `outputs/pretrain/`.

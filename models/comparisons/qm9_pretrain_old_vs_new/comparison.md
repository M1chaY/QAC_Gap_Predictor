# QM9 old-vs-new Optuna hyperparameter pretraining comparison

## Comparison contract

- Legacy parameter source originally searched on 30,902 samples.
- Current parameter source is the completed 200-trial study started on 2026-07-17.
- Both models were retrained on the same current 28,790-sample dataset, seed 42, batch size 64, and identical split indices.
- The saved models are restored to the epoch with minimum validation MAE; last-epoch metrics are retained separately and are not labeled as the saved checkpoint.

## Hyperparameters

| parameter | legacy_30902_search | current_200_trial_search |
| --- | --- | --- |
| gat_dims | 96 / 112 / 96 | 48 / 128 / 128 |
| mlp_dims | 112 / 112 / 64 / 128 / 128 | 80 / 16 / 112 |
| num_heads | 8 | 8 |
| dropout | 0.1 | 0.1 |
| lr | 0.001530738226 | 0.003107903369 |
| weight_decay | 0.0006803597487 | 1.441261987e-05 |
| model_parameters | 92385 | 49617 |

## Restored best-checkpoint results

| run | epoch | r2_test | r2_train | r2_val | mae_test | mae_train | mae_val | rmse_test | rmse_train | rmse_val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current_200_trial_search | 196 | 0.969193 | 0.975964 | 0.971443 | 0.143024 | 0.126873 | 0.142072 | 0.203046 | 0.181220 | 0.195910 |
| legacy_30902_search | 99 | 0.960953 | 0.968067 | 0.962582 | 0.164309 | 0.151512 | 0.164854 | 0.228592 | 0.208879 | 0.224257 |

## Test-set comparison

- Legacy test MAE: 0.164309 eV
- Current test MAE: 0.143024 eV
- Current minus legacy: -0.021284 eV (-12.95%).

## Excluded historical snapshot

The interrupted 27,076-sample Optuna snapshot archived on 2026-07-17 was not used because it had only 115 trials and no completed final evaluation.

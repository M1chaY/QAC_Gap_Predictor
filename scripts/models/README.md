# Model commands

| Command | Purpose |
| --- | --- |
| `qm9_search.py` | Run the persistent QM9 Optuna search |
| `qm9_pretrain.py` | Train the selected QM9 source model |
| `qac_finetune.py` | Run the fixed five-seed QAC fine-tuning protocol |
| `qac_predict.py` | Predict QAC gaps with one checkpoint |
| `qac_halide_screen.py` | Build the Cl/Br CAS-constrained Top5 |
| `qac_finetune_loss_plot.py` | Plot all five fine-tuning training-loss curves together |
| `training_plots.py` | Plot training and evaluation results |
| `prediction_plots.py` | Plot QAC candidate predictions |

Run commands from the repository root after `pip install -e .`. Maintained
configuration files are `configs/qm9_pretrain.json` and
`configs/qac_finetune.json`. Generated files go to `outputs/`.

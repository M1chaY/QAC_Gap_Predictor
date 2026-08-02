# Model layer

Project version: `4.0.1`. The formal Stage3 transfer run is complete; model
modules remain the reproducible implementation and plotting reads saved
artifacts without retraining.

| Module | Responsibility |
| --- | --- |
| `gap_gnn.py` | Configurable edge-aware GAT plus MLP regressor |
| `checkpoints.py` | Rebuild and load the recorded model/checkpoint schema |
| `training.py` | Epoch training and regression evaluation primitives |
| `qac_finetune_utils.py` | Legacy configurable finetune artifact compatibility |
| `loss_curves.py`, `scatter_plot.py` | Plot primitives used by reporting |

Search, pretraining and Stage3 orchestration live under `qac_gap.training`.
Candidate inference lives under `qac_gap.inference`.

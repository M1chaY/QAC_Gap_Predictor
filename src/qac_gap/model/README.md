# Model components

- `gap_gnn.py`: edge-aware GAT encoder and regression head.
- `checkpoints.py`: strict pretrained and fine-tuned checkpoint loading.
- `training.py`: shared train/evaluate primitives.
- `loss_curves.py` and `scatter_plot.py`: plotting primitives.

Workflow orchestration lives in `qac_gap.training`; command-line wrappers live
in `scripts/models/`.

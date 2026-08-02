# Versioned model checkpoints

This directory contains the model files required for reproducible inference.

- `qm9_pretrained.pt`: QM9 source-domain checkpoint used to initialize QAC
  fine-tuning.
- `qac_finetune/qac_finetuned_seed_<seed>.pt`: five QAC fine-tuned checkpoints
  for seeds `42`, `123`, `456`, `789`, and `2024`.

The default QAC prediction command uses the seed-42 checkpoint:

```powershell
conda run -n gnn_env python -m qac_gap.inference.qac_predict
```

Use `--model models/qac_finetune/qac_finetuned_seed_<seed>.pt` to select a
specific seed.  The corresponding training histories, fixed-Test metrics, and
candidate predictions are versioned under `outputs/qac_finetune/`.

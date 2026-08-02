# Regenerating figures

Rendered figures are intentionally not versioned to avoid storing large binary
assets in the repository.  The training histories and other source records in
`outputs/qac_finetune/` are versioned, so every figure can be recreated from a
clone of the repository.

From the repository root, generate the five-seed fine-tuning loss figure with:

```powershell
conda run -n gnn_env python scripts/models/qac_finetune_loss_plot.py
```

This writes PNG, SVG, PDF, and TIFF files to this directory.  They are local
derived artifacts and remain ignored by Git.

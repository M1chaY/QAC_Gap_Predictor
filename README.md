# QAC Gap Predictor

`Ver 5.1.0` provides a reproducible transfer-learning workflow for predicting
quaternary ammonium compound (QAC) energy gaps. A GAT encoder is pretrained on
QM9, fine-tuned on the labeled QAC set, and used to rank QAC candidates. The
final screening step retains chloride or bromide salts with a CAS number
returned by PubChem and validated by CAS format/checksum.

## Reproducible workflow

Install the package in a Python 3.11 environment:

```bash
pip install -e .
```

The maintained workflow is:

```bash
python scripts/data/prepare_qm9.py
python scripts/models/qm9_search.py
python scripts/models/qm9_pretrain.py
python scripts/data/prepare_qac.py
python scripts/models/qac_finetune.py --preflight
python scripts/models/qac_finetune.py
python scripts/models/qac_only_baseline.py --preflight
python scripts/models/qac_only_baseline.py
python scripts/models/qac_finetune_loss_plot.py
python scripts/models/qac_halide_screen.py
```

The repository includes the selected QM9 configuration, pretrained checkpoint,
prepared QAC dataset, fixed 24-molecule Test manifest, and SHA-256 input
fingerprints. Fine-tuning uses seeds `42, 123, 456, 789, 2024`, exactly 1,000
optimizer steps per seed, full-model optimization, a newly initialized QAC
prediction head, and fixed BatchNorm running statistics. Test data is not used
for optimization or model selection. The QAC-only control uses the same
architecture, split, seeds, optimizer settings, training budget, output-bias
calibration, and BatchNorm policy; its only intended difference is random
initialization of every model parameter.

Generated checkpoints, tables, logs, and run records are written to `outputs/`
and are versioned as formal workflow artifacts. Rendered figures are excluded
because they can be regenerated from those records; see `outputs/figures/README.md`.
The PowerShell 7 launcher
`scripts/workflows/run_qac_finetune.ps1` captures the training log and exit code.

## Results

- QM9 restored-best checkpoint: Test R2 `0.969193`, MAE `0.143024 eV`, RMSE
  `0.203046 eV`.
- QAC five-seed fixed-Test mean ± sample SD: R2 `0.900996 ± 0.021998`,
  MAE `0.168705 ± 0.022139 eV`, RMSE `0.216531 ± 0.023728 eV`.
- QAC-only random-initialization control: R2 `0.655138 ± 0.040816`, MAE
  `0.331892 ± 0.019044 eV`, RMSE `0.405468 ± 0.024569 eV`; pretrained
  transfer reduces mean MAE by `49.17%` and mean RMSE by `46.60%`.
- All three QAC metrics meet the configured acceptance thresholds.
- After Cl/Br CAS filtering, N9111, N8111, N6111, and Index 401 enter the Top5
  for all five seeds.

Detailed records are in:

- `reports/qm9_pretraining.md`
- `reports/qac_finetuning.md`
- `reports/qac_only_baseline.md`
- `reports/qac_halide_screening.md`
- `reports/transfer_learning_operations.md`

## Repository layout

```text
configs/              Versioned training protocols
data/                 Prepared datasets and fixed Test manifest
models/               Versioned QM9 and five-seed QAC fine-tuned checkpoints
reports/              Final result and reproducibility reports
scripts/data/         Data preparation commands
scripts/models/       Search, training, prediction, and screening commands
scripts/workflows/    Portable PowerShell workflow launcher
src/qac_gap/           Installable Python package
tests/                 Unit and protocol-safety tests
outputs/               Versioned runs; rendered figures are regenerated locally
```

## Verification

```bash
python -m unittest discover -s tests -v
python scripts/models/qac_finetune.py --preflight
python scripts/models/qac_only_baseline.py --preflight
python scripts/models/qac_only_baseline_validation.py
```

CAS presence means that PubChem exposes a checksum-valid CAS synonym for the
chloride or bromide structure. It does not establish supplier stock or
commercial availability.

The `XLogP <= 5` rule is an empirical hydrophobicity prefilter, not a universal
solubility threshold for permanently charged QAC salts in concentrated aqueous
electrolytes; see `reports/qac_finetuning.md` for the rationale and limitations.

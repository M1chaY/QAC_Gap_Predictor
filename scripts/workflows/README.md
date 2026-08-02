# Workflows

`run_qac_finetune.ps1` launches the complete five-seed QAC fine-tuning run and
captures its log and exit code under `outputs/qac_finetune/`.

From the repository root with PowerShell 7:

```powershell
pwsh -NoProfile -File scripts/workflows/run_qac_finetune.ps1 -Python python
```

Run the preflight before a long training job:

```powershell
python scripts/models/qac_finetune.py --preflight
```

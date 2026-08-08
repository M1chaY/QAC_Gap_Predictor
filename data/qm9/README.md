# Local QM9 download and cache

Project version: `Ver 5.1.0`.

This directory is intentionally excluded from version control because PyTorch
Geometric's QM9 source download and processed cache are large.  They are not
required in a clone that only runs QAC fine-tuning: the versioned
`data/qm9_prepared.joblib` and `models/qm9_pretrained.pt` are sufficient.

To download the official QM9 data from PyTorch Geometric and regenerate the
versioned QM9 preparation artifacts, install the project dependencies and run
from the repository root:

```powershell
conda run -n gnn_env python scripts/data/prepare_qm9.py
```

The command creates or reuses `raw/` and `processed/` below this directory,
then writes the curated CSV, rejection table, curation report, graph dataset,
and checksum records to the versioned `data/` directory.  Do not commit the
download/cache files under `data/qm9/raw/` or `data/qm9/processed/`.

## Directory contents

| Path | Purpose |
| --- | --- |
| `raw/` | Publisher/source files downloaded by the PyG QM9 dataset loader. See `raw/README.md`. |
| `processed/` | PyG's serialized local dataset cache and processing sentinels. See `processed/README.md`. |

Only the README files inside these directories are versioned. All downloaded
and processed cache files remain ignored because they are large and can be
recreated by the maintained command above.

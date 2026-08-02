# Data workflow entry points

Project version: `Ver 5.0beta2`.

This directory contains thin, reproducible entry points for the maintained
data pipeline.  Cleaning and graph-construction rules live in `qac_gap` rather
than in these scripts.

## Maintained commands

| Script | Purpose |
| --- | --- |
| `prepare_qm9.py` | Download/load PyG QM9, curate identities, record rejections, and build `data/qm9_prepared.joblib` |
| `prepare_qac.py` | Enumerate QAC cations and run/resume CID, property, and halide-CAS validation |
| `prepare_qac_labels.py` | Join the validated QAC identities to the DFT gold table and create `data/qac.csv` |
| `prepare_graphs.py` | Convert an arbitrary SMILES/target table into the project graph schema |
| `generate_qac_structures.py` | Export strict, converged QAC conformers as MOL files |
| `merge_qac_results.py` | Merge QAC metadata with DFT/model predictions |

Run commands from the repository root after installing the package in editable
mode:

```bash
python -m pip install -e . --no-deps
python scripts/data/prepare_qm9.py
python scripts/data/prepare_qac.py
python scripts/data/prepare_qac_labels.py
python scripts/data/prepare_graphs.py
```

## Cleaning contracts

- `src/qac_gap/data/qm9/README.md`: QM9 rejection reasons and audit outputs
- `src/qac_gap/data/qac/README.md`: PubChem status handling and deterministic filtering
- `src/qac_gap/molecule/README.md`: strict training conformers versus prediction-only fallback

Generated JSON/CSV reports describe a concrete run.  The README files next to
the implementations define the maintained policy.

Only the GB-scale PyG QM9 download/cache under `data/qm9/raw/` and
`data/qm9/processed/` is ignored by Git; its local acquisition instructions
are versioned in `data/qm9/README.md`. The curated datasets and formal
workflow outputs are versioned.
Maintained curated outputs are stored directly under `data/`.

For the current candidate-selection result, the formal salt condition
uses chloride and bromide CAS values only. The ranked-prefix query stops only
after each fine-tuning seed has five CAS-qualified candidates, so an exhaustive
378-candidate CAS census is not required for the reported Top5.

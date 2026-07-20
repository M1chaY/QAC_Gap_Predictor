# Dataset Preparation Scripts

This directory contains scripts for preparing and processing datasets
for the QAC Gap Predictor project.

## Scripts Overview

### dataset_qm9_workflow.py

Reproducible workflow for building the curated QM9 CSV and model-ready joblib.

Features:

- Download/load the official QM9 source through PyTorch Geometric
- Preserve the historical CHON/no-stereo scope
- Reject source-to-canonical formula changes and non-neutral structures
- Remove complete duplicate canonical-SMILES groups
- Write a rejected-row audit file and stage-count JSON report
- Generate the unchanged 9-node-feature/1-edge-feature/3-global-feature graphs

Usage:

```bash
python scripts/dataset_preparation/dataset_qm9_workflow.py
```

Outputs:

- `data/qm9.csv`
- `data/qm9_rejected.csv`
- `data/qm9_curation_report.json`
- `data/qm9_prepared.joblib`

Compare the current artifacts with the archived pre-refactor dataset:

```bash
python scripts/dataset_preparation/compare_qm9_datasets.py
```

### dataset_qac_workflow.py

Interactive workflow script for QAC cation dataset preparation.

Features:

- Generate QAC quaternary ammonium compounds (basic, no PubChem)
- Resumable PubChem validation pipeline:
  - Step 1: CID validation with retry/status/checkpoints; CID 0 is NOT_FOUND
  - Clean: retain only FOUND rows with positive CIDs
  - Step 2: Fetch properties directly by validated CID
  - Step 3: Query halide salts and validate CAS check digits
- Query errors stop cleaning and remain available for retry
- Data integrity verification using MD5 checksums

Usage:

```bash
python scripts/dataset_preparation/dataset_qac_workflow.py
```

Programmatic usage for step-by-step validation:

```python
from src import (
    clean_qac_dataset,
    step1_validate_cid,
    step2_add_properties,
    step3_query_halide_cas,
    run_full_validation_pipeline,
)

# Run individual steps
step1_validate_cid("input.csv", "output_with_cid.csv")
cleaned = clean_qac_dataset("output_with_cid.csv")
step2_add_properties(cleaned, "output_with_cid_with_props.csv")
step3_query_halide_cas("output_with_cid_with_props.csv", "output_with_cid_with_cas.csv")

# Or run the full pipeline
run_full_validation_pipeline("input.csv", verbose=True)
```

### structure_qac_generation.py

Script for generating 3D molecular structure files (.mol) from SMILES.

Features:

- Read the CID-cleaned SMILES list (CAS is not required)
- Generate 3D coordinates using RDKit (via `generate_mol_files`)
- Save molecular structures as MOL files

Usage:

```bash
python scripts/dataset_preparation/structure_qac_generation.py
```

## Dependencies

These scripts require the `src` module and the following packages:

- rdkit
- pandas
- torch-geometric (for QM9)

## Output Locations

- QM9 data: `data/qm9/`
- QAC data: `data/qac/`
- Molecular structures: `data/qac/mol_files/`

# Historical and diagnostic audit tools

These commands investigate a completed data build; they are not dependencies
of the maintained QM9/QAC preparation pipeline.

- `compare_qm9_datasets.py`: compare two explicitly supplied QM9 CSV/joblib pairs.
- `audit_qm9_graph_failures.py`: characterize strict-conformer rejections.
- `demo_rdkit_descriptor_version.py`: compare stored descriptors with the active RDKit version.

Audit outputs belong under `artifacts/audits/` and are ignored by Git.  Historical
inputs must be supplied explicitly instead of relying on a repository `history/`
directory.

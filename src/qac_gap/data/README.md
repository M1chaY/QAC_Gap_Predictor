# Dataset-specific workflows

Project version: `4.0.1`.

- `qm9/`: PyG source loading, identity curation, rejection audit, graph build.
- `qac/`: QAC enumeration, PubChem validation, DFT label preparation.

Graph representation and joblib storage are shared through
`qac_gap.dataset`; molecular identity and conformer rules live in
`qac_gap.molecule`.

Maintained CLI entry points are documented in `scripts/data/README.md`.

The completed Stage3 candidate result uses XLogP plus chloride/bromide CAS
constraints. General four-halide query support remains in the QAC module, but
an exhaustive all-candidate CAS table is not a required v4.0.1 asset.

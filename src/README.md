# Source package

`qac_gap` is the installable implementation behind the thin commands in
`scripts/`.

| Package | Responsibility |
| --- | --- |
| `data` | QM9 and QAC ingestion, curation, PubChem and CAS queries |
| `dataset` | Prepared graph datasets and deterministic splits |
| `molecule` | Molecular identity, descriptors, geometry and graph features |
| `model` | GAT model, checkpoints, training and plotting primitives |
| `training` | QM9 search/pretraining and the QAC fine-tuning protocol |
| `inference` | Gap prediction, result merging and Cl/Br CAS screening |
| `reporting` | Reproducible result plots |
| `io` | Integrity checks, serialization and logging |

Runtime outputs are written under the repository-level `outputs/` directory.

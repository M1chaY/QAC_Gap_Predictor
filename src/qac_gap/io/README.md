# Artifact and validation utilities

| Module | Responsibility |
| --- | --- |
| `integrity.py` | Dataset checksum metadata and verification |
| `serialization.py` | Shared SHA-256, JSON, and ordered CSV writing |
| `saver.py` | Graph dataset persistence with provenance |
| `file_loader.py`, `validator.py` | Generic user-table preparation |
| `training_logger.py` | Search/training logging |
| `report_saver.py` | Optuna JSON/Markdown rendering |

Workflow code imports these modules directly; `qac_gap.io` has no eager export
surface.

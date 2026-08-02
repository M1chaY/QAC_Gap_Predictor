# Python package layout

Package version: `4.0.1`.

The installable package is `qac_gap` under the standard `src/` layout.  Install
it from the repository root with:

```bash
python -m pip install -e . --no-deps
```

Import concrete modules rather than the package root:

```python
from qac_gap.data.qm9.pipeline import prepare_qm9_training_data
from qac_gap.dataset.joblib_loader import PreparedGraphDataset
from qac_gap.model.gap_gnn import GapPredictionGNN
```

The package root intentionally performs no eager imports.

The formal Stage3 transfer-learning run is complete. Runtime artifacts remain
under `artifacts/`; the versioned end-to-end report is
`reports/QAC_TRANSFER_LEARNING_COMPLETE_OPERATIONS_20260802.md`.

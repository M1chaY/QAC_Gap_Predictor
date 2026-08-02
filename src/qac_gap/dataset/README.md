# Graph datasets and splits

| Module | Responsibility |
| --- | --- |
| `pipeline.py` | SMILES-to-graph conversion with rejection reports |
| `feature_pipeline.py` | Shared global descriptor preparation |
| `joblib_loader.py` | Load the versioned graph/metadata/provenance bundle |
| `splitter.py` | Training seeds and deterministic index policies |

Use explicit imports:

```python
from qac_gap.dataset.joblib_loader import PreparedGraphDataset
from qac_gap.dataset.splitter import build_three_way_split_indices, set_seed
```

The removed CSV Dataset wrapper duplicated the maintained conversion pipeline;
all training workflows now consume prepared joblib artifacts.

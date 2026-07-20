# QM9 training-data comparison

The comparison uses the actual metadata stored beside the graph list in each joblib file.

| Metric | Archived dataset | Curated dataset | Change |
|---|---:|---:|---:|
| Curated CSV rows | 27111 | 28790 | +1679 |
| Model-ready graphs | 27076 | 28790 | +1714 |
| Unique SMILES | 27076 | 28790 | +1714 |
| Duplicate SMILES groups | 0 | 0 | +0 |
| Duplicate extra rows | 0 | 0 | +0 |
| Non-neutral graphs | 0 | 0 | +0 |
| SMILES spanning random splits (seed 42) | 0 | 0 | +0 |

## Gap distribution in model-ready graphs

| Statistic (eV) | Archived dataset | Curated dataset | Difference |
|---|---:|---:|---:|
| min | 0.669400 | 0.669400 | 0.000000 |
| p05 | 4.408245 | 4.405523 | -0.002721 |
| median | 6.043649 | 6.024601 | -0.019048 |
| mean | 6.154300 | 6.125026 | -0.029274 |
| std | 1.187796 | 1.165718 | -0.022078 |
| p95 | 8.557981 | 8.484510 | -0.073470 |
| max | 13.736308 | 13.736308 | 0.000000 |

## Chemical-integrity exclusions within the historical scope

- Formula changed during source-to-canonical round trip: 1741
- Formula-preserving but non-neutral canonical structure: 216
- Complete duplicate canonical-SMILES groups: 100 groups / 205 rows
- Curated records that still failed the unchanged 3D graph builder: 149
- Total archived graphs with nonzero net formal charge: 0 (this includes formula-changing records rejected at the earlier check)

## Compatibility and integrity checks

- New set is an exact SMILES/gap subset of the archived model-ready set: False
- Archived rows removed from model-ready training data: 83
- Node / edge / global feature dimensions: [9] / [1] / [3]
- Graph-to-metadata targets match: True
- Non-finite new graphs: 0
- New joblib lengths agree: True

# QM9 training-data comparison

The comparison uses the actual metadata stored beside the graph list in each joblib file.

| Metric | Archived dataset | Curated dataset | Change |
|---|---:|---:|---:|
| Curated CSV rows | 30937 | 28790 | -2147 |
| Model-ready graphs | 30902 | 28790 | -2112 |
| Unique SMILES | 30786 | 28790 | -1996 |
| Duplicate SMILES groups | 111 | 0 | -111 |
| Duplicate extra rows | 116 | 0 | -116 |
| Non-neutral graphs | 3358 | 0 | -3358 |
| SMILES spanning random splits (seed 42) | 54 | 0 | -54 |

## Gap distribution in model-ready graphs

| Statistic (eV) | Archived dataset | Curated dataset | Difference |
|---|---:|---:|---:|
| min | 0.669400 | 0.669400 | 0.000000 |
| p05 | 4.334774 | 4.405523 | 0.070750 |
| median | 6.021880 | 6.024601 | 0.002721 |
| mean | 6.117175 | 6.125026 | 0.007851 |
| std | 1.195448 | 1.165718 | -0.029730 |
| p95 | 8.481653 | 8.484510 | 0.002858 |
| max | 13.736308 | 13.736308 | 0.000000 |

## Chemical-integrity exclusions within the historical scope

- Formula changed during source-to-canonical round trip: 1741
- Formula-preserving but non-neutral canonical structure: 216
- Complete duplicate canonical-SMILES groups: 100 groups / 205 rows
- Curated records that still failed the unchanged 3D graph builder: 149
- Total archived graphs with nonzero net formal charge: 3358 (this includes formula-changing records rejected at the earlier check)

## Compatibility and integrity checks

- New set is an exact SMILES/gap subset of the archived model-ready set: False
- Archived rows removed from model-ready training data: 3909
- Node / edge / global feature dimensions: [9] / [1] / [3]
- Graph-to-metadata targets match: True
- Non-finite new graphs: 0
- New joblib lengths agree: True

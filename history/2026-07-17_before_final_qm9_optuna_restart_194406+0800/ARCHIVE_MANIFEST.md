# Optuna archive before final-QM9 restart

Archive time: 2026-07-17 19:44:06 +08:00

This directory preserves the interrupted Optuna search that used the superseded
27,076-record QM9 graph dataset.

## Archived study state

- Study name: `qm9_edge_aware_gnn_search`
- Dataset SHA-256: `29aea99fabc21e9769a51ab918b11447f5a3847a665e1a8677403c9b43ba643c`
- Dataset samples: 27,076
- Graph dimensions: node 9 / edge 1 / global 3
- Trials: 115 total
  - 54 complete
  - 60 pruned
  - 1 left RUNNING when the old process was stopped
  - 0 failed
- Best validation MAE: 0.14162613451480865

## Files

- `optuna_qm9_study.db`: complete SQLite study, including the interrupted trial
- `optuna_best_config.json`: latest intermediate best configuration
- `optuna_search_report.md`: intermediate human-readable report
- `optuna_search_20260717_004459.log`: complete training log

The active Optuna paths were emptied after this archive was verified. The new
study must use the final 28,790-record dataset with SHA-256
`5a9b67eb1b03def8a1714740d57bba00803e853874890041e0e88027c79c22ec`.

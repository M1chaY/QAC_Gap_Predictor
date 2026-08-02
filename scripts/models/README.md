# Model workflow entry points

项目版本：`4.0.1`。正式 Stage3 五种子训练、固定 Test 评估和候选预测已经
完成；本目录中的 Stage3 CLI 是复现入口，不需要为绘图重新运行训练。

本目录只保留薄 CLI。模型、训练协议、checkpoint 和推理逻辑位于
`src/qac_gap/`，测试不直接导入这里的脚本。

| Script | Source implementation | Purpose |
| --- | --- | --- |
| `optuna_gnn_framework.py` | `qac_gap.training.optuna_gnn_framework` | 持久化 QM9 Optuna 搜索 |
| `gnn_pretrain_onqm9.py` | `qac_gap.training.gnn_pretrain_onqm9` | 使用版本化最佳配置预训练 |
| `gnn_finetune_onqac.py` | `qac_gap.training.gnn_finetune_onqac` | 保留的通用/旧版策略微调入口 |
| `qac_finetune_stage3_reinit_head.py` | `qac_gap.training.qac_finetune_stage3_reinit_head` | 当前正式 Stage3 协议 |
| `prediction.py` | `qac_gap.inference.prediction` | 单 checkpoint 候选预测 |
| `plot_pretrain_results.py` | `qac_gap.reporting.plot_pretrain_results` | 预训练/微调结果图 |
| `prediction_plot.py` | `qac_gap.reporting.prediction_plot` | 候选筛选图 |

正式配置：

- `configs/qm9_optuna_best.json`
- `configs/qac_stage3_v1.json`
- `data/manifests/qac_fixed_test_24.csv`

新运行产物写入 `artifacts/`。当前版本化 QM9 基准模型仍为
`models/qm9_pretrained.pt`。

v4.0.1 的正式结果位于本机
`artifacts/stage3/qac_stage3_reinit_head/`，完整操作报告位于
`reports/QAC_TRANSFER_LEARNING_COMPLETE_OPERATIONS_20260802.md`。当前待办仅为
基于既有结果表生成图像。

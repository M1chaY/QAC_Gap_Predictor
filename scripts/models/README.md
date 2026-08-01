# models - 模型训练脚本

本目录包含 GNN 模型的超参数搜索和训练脚本。

## 工作流程

### 1. 超参数搜索

使用 Optuna 框架自动搜索最佳网络结构：

```bash
python scripts/models/optuna_gnn_framework.py
```

### 2. 最终训练

读取搜索结果进行完整训练：

```bash
python scripts/models/gnn_pretrain_onqm9.py
```

## 文件说明

| 文件 | 功能 |
| ---- | ---- |
| `optuna_gnn_framework.py` | Optuna 超参数搜索框架 |
| `gnn_pretrain_onqm9.py` | QM9 数据集预训练脚本 |
| `gnn_finetune_onqac.py` | QAC 统一微调脚本（基础、冻结和增强策略） |
| `prediction.py` | Gap 批量预测脚本 |
| `qac_finetune_stage3_reinit_head.py` | QAC Stage 3 五种子正式训练、门禁、Test和候选报告 |
| `qac_stage3_utils.py` | Stage 3 固定Test身份与XLogP排名工具 |

## 超参数搜索 (optuna_gnn_framework.py)

### 搜索空间

| 参数 | 范围 | 说明 |
| ---- | ---- | ---- |
| `gat_layer*_multiplier` | [1, 8] | 每层维度为 16 的整数倍 |
| `mlp_layer*_multiplier` | [1, 8] | 每层维度为 16 的整数倍 |
| `num_heads` | [2, 4, 8] | GAT 注意力头数 |
| `num_gat_layers` | [1, 3] | GAT 层数 |
| `num_mlp_layers` | [2, 5] | MLP 层数 |
| `dropout` | [0.1, 0.5] | Dropout 概率 |
| `lr` | [1e-4, 1e-2] | 学习率 (对数尺度) |
| `weight_decay` | [1e-6, 1e-3] | 权重衰减 (对数尺度) |

### 搜索策略

- 数据集划分：70% 训练 / 15% 验证 / 15% 测试
- 数据要求：metadata 与图数量一致，canonical SMILES 唯一
- 优化目标：验证集 MAE
- 每个 trial：最多 200 次迭代，早停耐心值 30
- 搜索早停：连续 30 个完成 trial 未改善；剪枝 trial 不参与计数
- trial 与最佳配置复训分别重置随机种子和 DataLoader 生成器
- 采样器：TPE (Tree-structured Parzen Estimator)
- 剪枝器：Median Pruner
- 模型：显式使用键级 `edge_attr`

### 搜索输出文件

| 文件 | 说明 |
| ---- | ---- |
| `models/params/optuna_best_config.json` | 最佳超参数配置 (JSON) |
| `models/params/optuna_search_report.md` | 搜索报告 (Markdown) |
| `models/params/optuna_qm9_study.db` | 可恢复的 study 和完整 trial 状态 |
| `models/params/optuna_trials.csv` | trial 参数、状态和指标审计表 |
| `models/log/optuna_search_*.log` | epoch 训练日志 |

重新运行时，只有数据 SHA-256、搜索空间版本、特征维度和训练配置均一致才会继续已有 study；否则脚本会拒绝混用结果。

## 预训练 (gnn_pretrain_onqm9.py)

### 训练策略

- 读取 `optuna_best_config.json` 中的网络结构
- 数据集划分与搜索阶段一致（相同随机种子）
- 最大迭代次数：1000
- 早停耐心值：50
- 学习率调度：ReduceLROnPlateau

### 预训练输出文件

| 文件 | 说明 |
| ---- | ---- |
| `models/qm9_pretrained.pt` | 预训练模型权重 |
| `models/params/qm9_pretrain_history.csv` | 每轮 Train/Val、学习率和耗时 |
| `models/params/qm9_pretrain_metrics.json` | 最后一轮与回滚最佳 checkpoint 的 Train/Val/Test 指标 |
| `models/params/qm9_pretrain_predictions.csv` | 最佳 checkpoint 的目标值、预测值和残差 |
| `models/params/qm9_pretrain_progress.json` | 可实时查看的训练进度 |
| `models/figures/qm9_pretrain_loss_curve.png` | 损失曲线图 |
| `models/figures/qm9_pretrain_scatter.png` | 预测散点图 |

正式模型始终保存验证集 MAE 最低 epoch 的权重。日志和指标会明确把
`last_epoch` 与 `restored_best_checkpoint` 分开，测试集不参与 checkpoint
选择。

### 派生比较归档

旧 Optuna 配置复现、新旧预训练模型比较以及其报告不属于当前可复现主链，已移至
本地忽略归档。正式 QM9 获取、处理、搜索与预训练代码和数据仍保留在仓库中。

## QAC 微调 (gnn_finetune_onqac.py)

冻结策略和数据增强可以独立组合：

| 策略 | 可训练层 | 无增强预设 | 双增强预设 |
| ---- | -------- | ---------- | ---------- |
| A | 全部 GAT 与 MLP | `baseline` | `all_trainable_augmented` |
| B | 仅 MLP 回归头 | `head_only` | `head_only_augmented` |
| C | 最后一层 GAT 与 MLP 回归头 | `last_gat_plus_head` | `last_gat_plus_head_augmented` |

默认使用 `last_gat_plus_head_augmented`，与合并前增强版一致。原基础版对应：

```bash
python scripts/models/gnn_finetune_onqac.py --preset baseline
```

可以独立覆盖增强强度，例如只启用坐标噪声：

```bash
python scripts/models/gnn_finetune_onqac.py \
  --preset last_gat_plus_head \
  --coord-noise-std 0.01 \
  --node-mask-ratio 0
```

### Stage 3 固定 Test 与五种子候选稳定性

正式入口为`qac_finetune_stage3_reinit_head.py`。它保留预训练 GAT 编码器、重置
MLP 回归头并冻结全部 BatchNorm running statistics。它会先验证六项不可变输入、
训练五个种子并严格审核 checkpoint；只有此后才允许一次固定 Test 评估和378个候选
的 XLogP <= 5 排名稳定性分析。

```bash
python scripts/models/qac_finetune_stage3_reinit_head.py --preflight
python scripts/models/qac_finetune_stage3_reinit_head.py
```

固定 Test 清单仍为`models/params/qac_fixed_test_24.csv`；完整协议和不可变哈希见
`models/params/QAC_STAGE3_HANDOFF_20260802.md`。Stage 1/2 旧流程及其产物已归档至
本地忽略目录，详见`docs/QAC_PRE_STAGE3_ARCHIVE_20260802.md`。

## 依赖关系

```text
dataset_qm9_workflow.py
        ↓
optuna_gnn_framework.py
        ↓
gnn_pretrain_onqm9.py
        ↓
finetune_gnn.py
```

## 注意事项

1. 运行前请确保已生成 `data/qm9_prepared.joblib` 数据集
2. Optuna 搜索可能需要较长时间，建议使用 GPU
3. 超参数搜索要求 SMILES 唯一；重复身份会在训练前直接报错
4. SQLite study 可以恢复计算，但正式结果仍应记录软件版本和数据 SHA-256

# QAC Gap Predictor：迁移学习完整操作报告

版本：`Ver 5.1.0`
日期：2026-08-03

本文记录当前正式、可复现的完整操作链。内容只包含数据构建、模型训练、
锁定评估、候选预测和 Cl/Br CAS 筛选，不包含开发期审查与方案探索。

## 1. 环境

- Python >= 3.11
- 依赖版本由 `requirements.txt` 固定
- 包配置与版本号位于 `pyproject.toml`

```bash
git clone <repository-url>
cd QAC_Gap_Predictor
python -m venv .venv
.venv\Scripts\activate
pip install -e .
python -m unittest discover -s tests -v
```

所有命令均从仓库根目录运行。新生成的训练、预测、日志和运行记录统一写入
`outputs/` 并提交 Git。`outputs/figures/` 下的渲染图片不提交，因为可由
版本化训练 history 按 `outputs/figures/README.md` 重建。

## 2. QM9 数据准备

入口：

```bash
python scripts/data/prepare_qm9.py
```

正式输入为 `data/qm9.csv`，图数据输出为
`data/qm9_prepared.joblib`。数据处理包含分子身份去重、结构解析、节点/键/
全局特征构建和目标值检查。最终保留 28,790 个唯一分子，特征维度为
9 个节点特征、1 个边特征和 3 个全局特征。

正式数据 SHA-256：
`5a9b67eb1b03def8a1714740d57bba00803e853874890041e0e88027c79c22ec`。

## 3. QM9 超参数选择

入口：

```bash
python scripts/models/qm9_search.py
```

固定随机种子 42，按 70%/15%/15% 划分为 20,153/4,318/4,319 个
train/validation/Test 分子。Optuna 总计执行 200 个 trial，每个 trial 最多
200 epoch，patience 为 30。选择依据仅为 validation MAE。

最终配置已固化在 `configs/qm9_pretrain.json`：

| 参数 | 值 |
| --- | --- |
| GAT dimensions | 48 -> 128 -> 128 |
| MLP dimensions | 80 -> 16 -> 112 |
| Attention heads | 8 |
| Dropout | 0.1 |
| Learning rate | 0.0031079033694069694 |
| Weight decay | 1.4412619866456982e-05 |

## 4. QM9 正式预训练

```bash
python scripts/models/qm9_pretrain.py
```

训练最多 1,000 epoch，early-stopping patience 为 50。正式运行在 epoch 246
停止，并恢复 epoch 196 的 validation-best 权重。版本化 checkpoint 位于
`models/qm9_pretrained.pt`，SHA-256 为
`444a8b5ea99e660f8328b97dc8d099d5ca4aab00fe304f80e0d1389a09b46a35`。

恢复后的 Test 指标为 R2 0.969193、MAE 0.143024 eV、RMSE 0.203046 eV。
训练历史和预测记录位于 `models/params/`，详细结果见
`reports/qm9_pretraining.md`。

## 5. QAC 数据构建

QAC 数据命令按需依次执行：

```bash
python scripts/data/generate_qac_structures.py
python scripts/data/prepare_qac_labels.py
python scripts/data/prepare_qac.py
python scripts/data/prepare_graphs.py
```

关键版本化输入为：

- `data/qac/qac_gap.xlsx`：QAC 标签；
- `data/qac/dataset_qac_c20_with_cid_cleaned.csv`：候选结构；
- `data/qac/dataset_qac_c20_with_cid_with_props.csv`：PubChem 属性；
- `data/qac_prepared.joblib`：训练用图数据；
- `data/manifests/qac_fixed_test_24.csv`：固定 24 分子 Test 身份清单。

Test 清单以分子身份和 Gap 固定，不随训练 Seed 重新划分。剩余 100 个分子
作为 development 数据。任何 Test DataLoader 均不会在训练阶段创建。

## 6. QAC 微调协议

唯一正式配置为 `configs/qac_finetune.json`，唯一训练入口为：

```bash
python scripts/models/qac_finetune.py --preflight
python scripts/models/qac_finetune.py
```

预检验证六项输入 SHA-256、数据规模、固定 Test 映射、checkpoint 结构和输出
目录状态。正式训练设置如下：

- 训练 Seed：42、123、456、789、2024；
- 每 Seed 精确 1,000 optimizer steps；
- batch size 8；AdamW；learning rate 0.0003；weight decay 0.0001；
- MAE/L1 loss；不使用数据增强；
- 保留 QM9 GAT 编码器参数及原始 BatchNorm running statistics；
- 初始化新的 QAC MLP、MLP BatchNorm 和输出层；
- 全模型参数参与优化；所有 BatchNorm running statistics 在训练期固定；
- 使用 development 数据进行输出偏置校准；
- 不使用 Test 做 early stopping、超参数选择或模型挑选。

PowerShell 7 可使用带日志的便携入口：

```powershell
pwsh -NoProfile -File scripts/workflows/run_qac_finetune.ps1 -Python python
```

每个 Seed 生成：

- `models/qac_finetune/qac_finetuned_seed_<seed>.pt`
- `outputs/qac_finetune/training_history_seed_<seed>.csv`

## 7. 固定 Test 门禁与评估

五个 checkpoint 全部生成后，程序逐项核对协议、Seed、输入哈希、development/
Test 索引、训练步数、BatchNorm 策略、模型配置和 checkpoint 可加载性。门禁记录
写入 `outputs/qac_finetune/test_gate_record.json`。

只有五个 checkpoint 全部通过，程序才构造固定 Test DataLoader，并首先创建
`test_evaluation_record.json`，随后逐 Seed 评估。汇总结果写入：

- `locked_test_metrics_by_seed.csv`
- `locked_test_predictions_seed_<seed>.csv`
- `finetune_summary.json`
- `finetune_report.md`

五 Seed 均值 ± sample SD 为 R2 0.900996 ± 0.021998、MAE
0.168705 ± 0.022139 eV、RMSE 0.216531 ± 0.023728 eV，全部达到
R2 > 0.8、MAE < 0.25 eV、RMSE < 0.3 eV 的验收条件。

## 8. QAC-only 随机初始化对照

独立配置和入口为：

```bash
python scripts/models/qac_only_baseline.py --preflight
python scripts/models/qac_only_baseline.py
```

该对照与迁移学习使用完全相同的 100/24 身份划分、网络结构、五个 Seed、
优化器与 1,000-step 预算、输出偏置校准、全模型训练和 BatchNorm 策略。
唯一预设差异是所有模型参数从随机值开始；经过哈希验证的 QM9 checkpoint
只提供结构元数据，不向 QAC-only 模型载入任何参数。

QAC-only 固定 Test 的五 Seed 结果为 R2 0.655138 ± 0.040816、MAE
0.331892 ± 0.019044 eV、RMSE 0.405468 ± 0.024569 eV。相较之下，
预训练迁移的平均 R2 提高 0.245858，MAE 降低 0.163187 eV（49.17%），
RMSE 降低 0.188936 eV（46.60%）。逐 Seed 指标、门禁记录、预测值和
checkpoint 位于 `outputs/qac_only_baseline/` 与
`models/qac_only_baseline/`，正式说明见
`reports/qac_only_baseline.md`。

## 9. 候选预测

固定 Test 评估后，同一批五个 checkpoint 对 378 个 QAC 候选逐一预测。程序
附加 PubChem XLogP，保留 XLogP <= 5 的 185 个候选，并对每个 Seed 按
predicted_gap 升序、SMILES 破同分排序。输出位于
`outputs/qac_finetune/predictions/`：

- `qac_candidates_seed_<seed>.csv`
- `qac_candidate_prediction_summary.csv`
- `qac_top5_selection_frequency.csv`
- `qac_target_rank_stability.csv`

## 10. 氯化盐/溴化盐 CAS 约束 Top5

```bash
python scripts/models/qac_halide_screen.py
```

脚本按每个 Seed 的候选排名向下查询氯化盐与溴化盐，仅接受 PubChem 同义词中
通过 CAS 格式和校验位验证的号码；查询状态会保存，可在网络中断后继续。每个
Seed 查询至取得 5 个 CAS 合格候选为止。输出包括：

- `qac_ranked_chloride_bromide_cas.csv`
- `qac_chloride_bromide_top5_by_seed.csv`
- `qac_chloride_bromide_top5_frequency.csv`
- `qac_chloride_bromide_top5_summary.json`
- `qac_chloride_bromide_top5_report.md`

正式结果共查询 28 个排名前缀去重候选。原始 Top5 的 CAS 命中为 10/25 槽位
(40.0%)，去重后为 2/5 候选 (40.0%)。N9111、N8111、N6111 和 Index 401
在五个 Seed 的 CAS 约束 Top5 中均为 100% 入选率。这里的“CAS 合格”不等同于
供应商库存或商业可采购性。

## 11. 完整性验证

```bash
python -m unittest discover -s tests -v
python scripts/models/qac_finetune.py --preflight
python scripts/models/qac_only_baseline.py --preflight
python scripts/models/qac_only_baseline_validation.py
```

复现时应同时核对 `configs/qac_finetune.json` 中六项 SHA-256、五个训练历史的
累计 optimizer steps、Test 门禁记录及每个输出 CSV 的行数。最终科学结果分别
见 `reports/qm9_pretraining.md`、`reports/qac_finetuning.md`、
`reports/qac_only_baseline.md` 和 `reports/qac_halide_screening.md`。

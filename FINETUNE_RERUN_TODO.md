# Ver 5.0 正式发布与微调复现清单

更新时间：2026-08-03

仓库：`E:\Github\QAC_Gap_Predictor`

当前分支：`main`

当前提交：`d8a70bc483167376a55c7104652300ab83ec3ccd`

当前标签：`v5.0.0`

## 1. 当前状态

- [x] 正式代码已从旧命名重构为 `finetune`。
- [x] 运行记录目录已统一为版本化的 `outputs/`；渲染图片可由记录重建且不提交。
- [x] README、配置和正式报告已更新。
- [x] 五 Seed 同图损失绘图脚本已完成。
- [x] 完整测试共 68 项，全部通过。
- [x] `Ver 5.0beta2` 已提交并推送至 GitHub。
- [x] `Ver 5.0` 已完成五 Seed 微调复现、结果版本化与正式发布。
- [ ] **尚未使用重构后的 `finetune` 入口重新训练。**
- [ ] 当前不存在 `outputs/qac_finetune/`。

旧运行结果和开发期材料保存在本地 Git 忽略目录 `archive/`，不要提交、移动、
删除或作为新运行输入。正式流程使用当前 `configs/`、`data/`、`models/`、
`scripts/`、`src/`，并将其直接运行记录版本化到 `outputs/`（渲染图片除外）。

## 2. 本轮唯一主要目标

使用 `Ver 5.0` 的正式入口重新运行 QAC 五 Seed 微调，确认当前仓库可以从
版本化 QM9 checkpoint 和 QAC 输入复现训练、固定 Test 指标、候选排名、五 Seed
损失图以及 Cl/Br CAS 约束 Top5。

QM9 超参数搜索和预训练**无需重跑**。正式源模型已经版本化为
`models/qm9_pretrained.pt`，并由微调预检核对 SHA-256。

## 3. 固定协议，不得临时修改

配置文件：`configs/qac_finetune.json`。

- Development：100 个分子，全部用于训练和输出偏置校准。
- Test：`data/manifests/qac_fixed_test_24.csv` 固定的 24 个分子。
- Seed：42、123、456、789、2024。
- 每个 Seed：精确 1,000 optimizer steps。
- Batch size：8。
- Optimizer：AdamW。
- Learning rate：0.0003。
- Weight decay：0.0001。
- Loss：MAE/L1。
- 初始化：保留 QM9 GAT 编码器与原始 BatchNorm state，建立新的 QAC 预测头。
- 训练范围：全模型参数可训练。
- BatchNorm：训练期间不更新 running statistics。
- 不设置 validation split，不做 early stopping。
- 不得使用固定 Test 调参、选择 Seed、选择 checkpoint 或改变训练预算。

## 4. 开始前检查

- [ ] 确认工作目录为仓库根目录。
- [ ] 确认 Git 状态；本交接文件可能是唯一未提交文件。
- [ ] 确认 `gnn_env` 可用。
- [ ] 执行完整预检：

```powershell
conda run -n gnn_env python scripts/models/qac_finetune.py --preflight
```

预期输出必须包含：

```text
Fine-tuning preflight passed
development=100
locked Test=24
```

预检还必须验证以下六项 SHA-256：

| 输入 | SHA-256 |
| --- | --- |
| QAC prepared dataset | `7e89920778a50abd254afc0373bf0ba4713d497ab10346b58f3da6688bf172de` |
| QM9 pretrained checkpoint | `444a8b5ea99e660f8328b97dc8d099d5ca4aab00fe304f80e0d1389a09b46a35` |
| Fixed Test manifest | `8e5cf7aa189f86d2e189de50213464154c5b251cf49f3fd47ac974c49edd9f30` |
| Candidate CSV | `e797f5a8643c0b4108d05b88a3153d2af2cd0e2c4bda384faa1092e8862f8e4a` |
| Gold-label XLSX | `d1c92ff00cec072a826a0fa590b47009297020c44f958abc6564232a55085c1f` |
| Property CSV | `4c9fea7eb6869003c2a79d32fa35844be4a09ba5a24dadb41c2c9db4a8ada732` |

若预检失败，停止训练并查明输入漂移原因；不要修改预期哈希来绕过检查。

## 5. 运行五 Seed 微调

- [ ] 使用 PowerShell 7 启动正式工作流：

```powershell
pwsh -NoProfile -File scripts/workflows/run_qac_finetune.ps1 `
  -Python "C:\Users\41315\.conda\envs\gnn_env\python.exe"
```

该入口会顺序训练五个 Seed，保存日志和退出码，并在五个 checkpoint 全部通过
门禁后执行固定 Test 评估与候选预测。

运行记录：

```text
outputs/qac_finetune/qac_finetune.log
outputs/qac_finetune/qac_finetune_exit_code.txt
```

完成标准：退出码文件内容为 `0`，日志结尾不存在 traceback 或 gate failure。

如果运行中断，可重新执行同一命令。程序会复用成对存在且验证通过的 checkpoint
和训练历史；不要手工拼接半成品。如果某个 Seed 只有 checkpoint 或只有 history，
先记录现场并诊断，不要直接删除。

## 6. 核对训练产物

- [ ] 五个 checkpoint 均存在：

```text
outputs/qac_finetune/checkpoints/qac_finetuned_seed_42.pt
outputs/qac_finetune/checkpoints/qac_finetuned_seed_123.pt
outputs/qac_finetune/checkpoints/qac_finetuned_seed_456.pt
outputs/qac_finetune/checkpoints/qac_finetuned_seed_789.pt
outputs/qac_finetune/checkpoints/qac_finetuned_seed_2024.pt
```

- [ ] 五份训练历史均存在：

```text
outputs/qac_finetune/training_history_seed_42.csv
outputs/qac_finetune/training_history_seed_123.csv
outputs/qac_finetune/training_history_seed_456.csv
outputs/qac_finetune/training_history_seed_789.csv
outputs/qac_finetune/training_history_seed_2024.csv
```

- [ ] 每份 history 应有 77 行 epoch：前 76 个 epoch 各 13 steps，最后一个
  epoch 12 steps，累计精确 1,000 steps。
- [ ] 每份 history 至少包含 `epoch`、`optimizer_steps_this_epoch`、
  `optimizer_steps_total`、`online_train_mae`。
- [ ] Test 门禁与评估记录存在：

```text
outputs/qac_finetune/test_gate_record.json
outputs/qac_finetune/test_evaluation_record.json
outputs/qac_finetune/locked_test_metrics_by_seed.csv
outputs/qac_finetune/locked_test_predictions_seed_*.csv
outputs/qac_finetune/finetune_summary.json
outputs/qac_finetune/finetune_report.md
```

- [ ] 候选预测输出存在：

```text
outputs/qac_finetune/predictions/qac_candidates_seed_*.csv
outputs/qac_finetune/predictions/qac_candidate_prediction_summary.csv
outputs/qac_finetune/predictions/qac_top5_selection_frequency.csv
outputs/qac_finetune/predictions/qac_target_rank_stability.csv
```

## 7. 复现验收

历史正式结果仅作为复现参照，不得据此调整协议：

| 指标 | 五 Seed 历史 mean ± sample SD | 项目阈值 |
| --- | ---: | ---: |
| R2 | 0.901307 ± 0.025859 | > 0.8 |
| MAE | 0.169678 ± 0.028104 eV | < 0.25 eV |
| RMSE | 0.215799 ± 0.027807 eV | < 0.3 eV |

- [ ] 新运行的三个均值全部达到项目阈值。
- [ ] 核对五 Seed 分散程度，不只看最佳 Seed。
- [ ] 核对每 Seed 的 378 个候选预测和 185 个 XLogP <= 5 排名候选。
- [ ] 核对 N9111、N8111、N6111 的预测 Gap 和排名稳定性。
- [ ] 如数值与历史结果存在轻微浮点/GPU差异，只记录差异，不调参。
- [ ] 如未达到阈值，停止在诊断阶段；不要反复访问固定 Test 或修改协议后继续
  试到通过。

## 8. 绘制五 Seed 训练损失同图

- [ ] 运行：

```powershell
conda run -n gnn_env python scripts/models/qac_finetune_loss_plot.py
```

默认输入为五份 `training_history_seed_*.csv`，默认输出为：

```text
outputs/figures/qac_finetune_five_seed_loss.png
outputs/figures/qac_finetune_five_seed_loss.svg
outputs/figures/qac_finetune_five_seed_loss.pdf
outputs/figures/qac_finetune_five_seed_loss.tiff
```

- [ ] 检查五条线均出现且图例 Seed 顺序正确。
- [ ] 检查坐标轴、标题和图例无重叠或裁切。
- [ ] PNG/TIFF 为 600 dpi；SVG/PDF 文本保持可编辑。
- [ ] 论文最终排版时再根据目标期刊栏宽调整尺寸。
- [ ] 图片不提交；保留版本化训练 history，并由
  `outputs/figures/README.md` 的命令重建。

## 9. 重新执行 Cl/Br CAS 约束筛选

该步骤需要访问 PubChem。只查询 chloride 和 bromide，不扩展到其他卤化盐。

- [ ] 运行：

```powershell
conda run -n gnn_env python scripts/models/qac_halide_screen.py
```

查询状态会持续写入 CSV；网络中断后可重新运行继续。预期输出：

```text
outputs/qac_finetune/predictions/qac_ranked_chloride_bromide_cas.csv
outputs/qac_finetune/predictions/qac_chloride_bromide_top5_by_seed.csv
outputs/qac_finetune/predictions/qac_chloride_bromide_top5_frequency.csv
outputs/qac_finetune/predictions/qac_chloride_bromide_top5_summary.json
outputs/qac_finetune/predictions/qac_chloride_bromide_top5_report.md
```

- [ ] 每个 Seed 都必须得到 5 个满足条件的候选。
- [ ] CAS 必须通过格式与校验位验证。
- [ ] 报告原始 Top5 槽位命中率、去重候选命中率和五 Seed 入选频率。
- [ ] 明确 CAS 存在不等同于供应商库存或商业可采购性。

历史参照：共查询 38 个排名前缀候选；原 Top5 槽位命中率 9/25（36.0%）；
去重候选命中率 2/6（33.3%）。N9111、N8111、N6111 和 Index 401 的历史
CAS 约束 Top5 入选率均为 100%。这些数值只用于核对，不用于修改排名协议。

## 10. 更新报告与最终验证

- [ ] 用新运行结果更新 `reports/qac_finetuning.md`。
- [ ] 用新 CAS 结果更新 `reports/qac_halide_screening.md`。
- [ ] 如操作或输出路径发生实际变化，再更新
  `reports/transfer_learning_operations.md` 和 `README.md`。
- [ ] 不因本次微调重跑修改 `reports/qm9_pretraining.md`。
- [ ] 执行完整测试：

```powershell
conda run -n gnn_env python -m unittest discover -s tests -v
git diff --check
```

- [ ] 确认 `archive/` 仍被 Git 忽略，且 `outputs/` 的正式运行记录会被 Git
  跟踪（`outputs/figures/` 的渲染图片除外）。
- [ ] 汇总新旧指标差异、最终图片路径、CAS 入选率和验证结果。
- [ ] 等用户确认后再决定是否提交、推送，以及是否从 beta 升级为正式版本。

## 11. 新对话建议开场指令

可在新对话中直接发送：

> 请先完整阅读仓库根目录的 `FINETUNE_RERUN_TODO.md`，然后从第 4 节开始执行。
> 严格保持 `configs/qac_finetune.json` 的固定协议，不重跑 QM9，不使用固定 Test
> 调参。持续汇报训练状态，完成后核对输出、绘制五 Seed 损失图、运行 Cl/Br
> CAS 筛选并更新正式报告。未经我确认不要提交或推送 GitHub。

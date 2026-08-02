# QAC Stage3 协议交接记录（2026-08-02）

> v4.0.1 完成状态：本文件保留为 Stage3 执行前的协议来源记录。正式五种子
> 训练、Test 门禁与一次性评估、378 候选预测及 Cl/Br CAS 约束 Top5 已完成。
> 最终操作、结果和产物清单以
> `reports/QAC_TRANSFER_LEARNING_COMPLETE_OPERATIONS_20260802.md` 为准。

## 0. v4.0.1 最终结果

- 固定 24 分子 Test：`R² = 0.901307 ± 0.025859`；
- 固定 24 分子 Test：`MAE = 0.169678 ± 0.028104 eV`；
- 固定 24 分子 Test：`RMSE = 0.215799 ± 0.027807 eV`；
- 三个预设 Test 目标全部达到；
- 378 个候选五 Seed 预测完成，185 个候选满足 `XLogP <= 5`；
- Cl/Br CAS 约束 Top5 已完成，N9111、N8111、N6111、Index 401 的五 Seed
  入选率均为 100%；
- 当前剩余正式工作为使用已保存结果绘图，不再重新训练或访问固定 Test。

## 1. 交接目标

本记录定义的任务是完成一个正式五种子训练与评估流程：使用严格CV已经选出的
`pretrained_reinit_head`方案，在固定24分子Test之外的全部100个开发样本上训练
5个最终模型；只有5个训练checkpoint全部通过配置、索引、哈希和步数门禁后，
才能统一评估固定Test，随后生成全部378个QAC候选的五种子预测和
`XLogP <= 5`排名稳定性报告。

不要重新做QM9预训练，也不要覆盖现有正式预训练模型或以前的QAC模型。

## 2. 当前最重要结论

严格归因CV表明，问题主要来自QM9任务回归头，而不是预训练GAT编码器。

最优方案为：

1. 从当前`models/qm9_pretrained.pt`加载完整模型；
2. 保留全部GAT权重、GAT BatchNorm仿射参数及其QM9 running statistics；
3. 重新初始化全部`mlp_layers`、全部`mlp_bns`和`output_layer`；
4. 全量微调所有参数（strategy A）；
5. 训练期间所有BatchNorm模块均保持`eval()`，即running mean/variance不更新；
6. MLP BatchNorm因为执行了`reset_parameters()`，其仿射参数和running statistics
   都是新初始化状态；其仿射参数可训练，但running statistics固定为初始化值；
7. 不得在训练前或训练后重新估计/重校准任何BatchNorm running statistics。

这一区分非常重要：不能笼统理解为“保留全部QM9 BN”。实际是保留GAT BN，
重置MLP BN，然后在QAC训练期间固定所有BN的running statistics。

### 严格CV结果

| 方案 | R2 mean +/- SD | MAE mean +/- SD (eV) | RMSE mean +/- SD (eV) |
| --- | ---: | ---: | ---: |
| 预训练GAT + 重置回归头 | **0.867085 +/- 0.015100** | **0.181942 +/- 0.012750** | **0.268708 +/- 0.015399** |
| 完全随机初始化 | 0.736045 +/- 0.012162 | 0.294639 +/- 0.002348 | 0.379015 +/- 0.008766 |
| 原预训练checkpoint直接全量微调 | 0.517685 +/- 0.006942 | 0.393754 +/- 0.004370 | 0.512420 +/- 0.003681 |
| 重置头部后重校准BN | -0.079381 +/- 0.285552 | 0.586521 +/- 0.050120 | 0.761704 +/- 0.105694 |
| 原checkpoint重校准BN | -3.165269 +/- 0.334706 | 1.141089 +/- 0.056974 | 1.505085 +/- 0.059887 |

最优方案三个CV训练种子的完整OOF结果：

| seed | R2 | MAE (eV) | RMSE (eV) |
| ---: | ---: | ---: | ---: |
| 42 | 0.883151 | 0.169986 | 0.252221 |
| 123 | 0.853185 | 0.195361 | 0.282718 |
| 456 | 0.864920 | 0.180479 | 0.271184 |

三个预设目标在开发集OOF中均通过：`R2 > 0.8`、`MAE < 0.25 eV`、
`RMSE < 0.30 eV`。

## 3. 不得变更的输入与指纹

开始训练前必须重新计算SHA-256并与下表逐项比较；任一不一致时停止，不得静默继续。

| 输入 | SHA-256 |
| --- | --- |
| `data/qac_prepared.joblib` | `7e89920778a50abd254afc0373bf0ba4713d497ab10346b58f3da6688bf172de` |
| `models/qm9_pretrained.pt` | `444a8b5ea99e660f8328b97dc8d099d5ca4aab00fe304f80e0d1389a09b46a35` |
| `data/manifests/qac_fixed_test_24.csv` | `8e5cf7aa189f86d2e189de50213464154c5b251cf49f3fd47ac974c49edd9f30` |
| `data/qac/dataset_qac_c20_with_cid_cleaned.csv` | `e797f5a8643c0b4108d05b88a3153d2af2cd0e2c4bda384faa1092e8862f8e4a` |
| `data/qac/qac_gap.xlsx` | `d1c92ff00cec072a826a0fa590b47009297020c44f958abc6564232a55085c1f` |
| `data/qac/dataset_qac_c20_with_cid_with_props.csv` | `4c9fea7eb6869003c2a79d32fa35844be4a09ba5a24dadb41c2c9db4a8ada732` |

固定Test索引必须通过`resolve_fixed_test_indices()`按分子身份从清单解析，不能重新随机划分。
当前应解析为24个Test和100个开发样本，二者交集必须为0。

## 4. 正式训练协议

### 4.1 五个训练种子

必须使用且仅使用：

```text
42, 123, 456, 789, 2024
```

这些种子控制头部重新初始化、DataLoader shuffle、Dropout和CUDA训练随机性；
它们不得改变固定Test身份。

### 4.2 每个种子的模型初始化

初始化顺序必须如下：

```python
set_seed(seed)
model = create_model_from_checkpoint(pretrained_checkpoint, device)

for module in [*model.mlp_layers, *model.mlp_bns, model.output_layer]:
    module.reset_parameters()

# 使用全部100个开发样本，训练前只校准输出截距
initial_bias_shift = mean(development_target - model_prediction)
model.output_layer.bias += initial_bias_shift

configure_trainable_layers(model, "A")
```

不得重置`gat_layers`或`gat_bns`。不得调用`reset_running_stats()`或任何BN重校准流程。

### 4.3 优化器与训练预算

| 参数 | 固定值 |
| --- | ---: |
| optimizer | AdamW |
| learning rate | `3e-4` |
| weight decay | `1e-4` |
| loss | MAE / L1 |
| batch size | `8` |
| optimizer steps | **精确1000步** |
| 数据增强 | 无 |
| 冻结策略 | A，全量微调 |

100个样本、batch size 8时每个完整epoch为13步。因此1000步应表现为：

- 前76个完整epoch：`76 * 13 = 988`步；
- 第77个部分epoch：12步；
- 总计：1000步。

不能把“1000 optimizer steps”误写成“1000 epochs”。最后部分epoch只运行12个batch。

每次调用`model.train()`后，必须立刻把所有BatchNorm模块切回`eval()`：

```python
model.train()
for module in model.modules():
    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
        module.eval()
```

这样BN仿射参数仍可通过梯度更新，但running mean/variance不会变化。

### 4.4 训练后输出bias校准

完成第1000步后，在`model.eval()`模式下对全部100个开发样本预测，并再次执行：

```python
final_bias_shift = mean(development_target - model_prediction)
model.output_layer.bias += final_bias_shift
```

该步骤是最优CV方案的一部分，必须保存`initial_bias_shift`和`final_bias_shift`。
不得在此阶段读取固定Test。

## 5. Checkpoint与Test门禁

正式脚本已经实现为：

```text
scripts/models/qac_finetune_stage3_reinit_head.py
```

Stage 1/2 的原始实现已在2026-08-02移入本地忽略归档；其中经审查后仍属于正式
流程的固定Test身份解析、XLogP合并和排名逻辑已提炼到
`src/qac_gap/training/qac_stage3_utils.py`。归档范围见
`docs/QAC_PRE_STAGE3_ARCHIVE_20260802.md`。

不要覆盖任何`qac_finetuned_stage2_seed_*.pt`。新checkpoint建议命名为：

```text
models/qac_finetuned_stage3_reinit_head_seed_42.pt
models/qac_finetuned_stage3_reinit_head_seed_123.pt
models/qac_finetuned_stage3_reinit_head_seed_456.pt
models/qac_finetuned_stage3_reinit_head_seed_789.pt
models/qac_finetuned_stage3_reinit_head_seed_2024.pt
```

每个checkpoint至少应保存：

- `model_state_dict`、`model_config`、`dataset_info`；
- protocol，例如`stage3_pretrained_encoder_reinitialized_head_v1`；
- seed；
- 100个development indices和24个locked test indices；
- 所有输入SHA-256；
- 初始化策略的明确字段；
- lr、weight decay、loss、batch size；
- 精确optimizer step计数；
- epoch数和最后部分epoch步数；
- `initial_bias_shift`、`final_bias_shift`；
- 训练后开发集R2/MAE/RMSE；
- `test_status = "LOCKED_NOT_EVALUATED"`。

只有下列条件全部满足，才能构造Test DataLoader：

1. 5个预期checkpoint全部存在；
2. seed恰好为`42, 123, 456, 789, 2024`且无重复；
3. 每个checkpoint的输入哈希一致；
4. development/test indices完全一致且互斥；
5. 每个checkpoint精确训练1000步；
6. 初始化策略、优化器参数和BN策略一致；
7. 每个checkpoint仍标记为`LOCKED_NOT_EVALUATED`。

门禁通过后写独立的`test_gate_audit.json`，再对固定24分子Test统一评估一次。
Test指标和逐样本预测应保存到外部CSV/JSON，不要为了追加Test字段而改写训练checkpoint。

## 6. Test结果解释边界

固定24分子Test已经在以前失败的Stage 2方案上评估过一次：

| 指标 | Stage 2 mean +/- SD |
| --- | ---: |
| R2 | 0.413331 +/- 0.287495 |
| MAE | 0.456181 +/- 0.150439 eV |
| RMSE | 0.511657 +/- 0.152920 eV |

因此该Test已不再是从未查看过的全新盲测集。新方案的选择完全来自开发集CV，
下一次Test可以作为预注册方案的重复/确认性评估，但报告中不得声称它是首次完全盲测。
如果结果未达目标，禁止根据这24个Test样本继续调参；应返回开发集CV或引入新的外部验证数据。

正式目标仍为五种子Test均值：

- `R2 > 0.8`；
- `MAE < 0.25 eV`；
- `RMSE < 0.30 eV`。

同时报告每个指标的sample SD（`ddof=1`）、min、max和每个seed的原始结果。

## 7. 候选预测与排名

Test门禁通过且5个模型完成评估后，对全部378个候选预测：

1. 只生成一次确定性候选3D图，供五个模型共同使用；
2. 每个seed保存全部378行预测，不得只保存top候选；
3. 合并PubChem XLogP；属性表必须378行、`property_status == COMPLETE`且无缺失XLogP；
4. `XLogP <= 5`是硬筛选条件；当前预计185/378个候选进入排名池；
5. 仅在有效池内按`predicted_gap`升序、SMILES稳定破同分生成排名；
6. 每个seed的top-5数量必须恰好为5；
7. 汇总每个候选的Gap mean +/- sample SD、rank mean +/- sample SD、
   rank min/max、top-5 count和frequency；
8. 单独报告N6111、N8111、N9111，其中N9111的XLogP为5.0，应按`<=5`纳入。

建议新输出目录：

```text
artifacts/stage3/qac_stage3_reinit_head/
artifacts/stage3/qac_stage3_reinit_head/predictions/
```

至少应产生：

```text
artifacts/stage3/qac_stage3_reinit_head/training_history_seed_*.csv
artifacts/stage3/qac_stage3_reinit_head/locked_test_predictions_seed_*.csv
artifacts/stage3/qac_stage3_reinit_head/locked_test_metrics_by_seed.csv
artifacts/stage3/qac_stage3_reinit_head/test_gate_audit.json
artifacts/stage3/qac_stage3_reinit_head/stage3_summary.json
artifacts/stage3/qac_stage3_reinit_head/stage3_report.md
artifacts/stage3/qac_stage3_reinit_head/predictions/qac_candidates_seed_*.csv
artifacts/stage3/qac_stage3_reinit_head/predictions/qac_candidate_prediction_summary.csv
artifacts/stage3/qac_stage3_reinit_head/predictions/qac_top5_selection_frequency.csv
artifacts/stage3/qac_stage3_reinit_head/predictions/qac_target_rank_stability.csv
```

## 8. 必须执行的完整性检查

交付前至少验证：

- 5个checkpoint均能严格加载；
- 5个训练历史的optimizer steps总数均为1000；
- 每个Test预测CSV恰好24行，分子顺序与固定清单一致；
- 每个候选预测CSV恰好378行；
- 每个候选预测CSV恰好5个`is_top5=True`；
- 所有非空`candidate_rank`对应`xlogp <= 5`；
- 候选汇总恰好378行；
- N6111、N8111、N9111各恰好匹配1行；
- 统计SD使用`ddof=1`；
- 报告明确列出是否达到三个Test目标；
- 训练日志完整保存stdout/stderr。

当前`gnn_env`可执行训练但没有安装`pytest`。不要未经用户确认安装依赖。
可以执行`py_compile`、smoke run和独立运行时断言；若pytest仍缺失，交付时必须明确说明
哪些检查已执行、哪些测试未执行。

## 9. Windows运行约束

训练环境：

```text
C:\Users\41315\.conda\envs\gnn_env\python.exe
```

PowerShell必须使用PowerShell 7（`pwsh.exe`）；若机器仍找不到`pwsh`，不要静默改用
Windows PowerShell 5.1。训练命令应使用`python -u`并通过日志文件保留stdout/stderr。

示例命令应在脚本完成并通过smoke test后调整为：

```powershell
C:\Users\41315\.conda\envs\gnn_env\python.exe -u scripts/models/qac_finetune_stage3_reinit_head.py 2>&1 | Tee-Object -FilePath artifacts/stage3/qac_stage3_reinit_head_run.log
```

## 10. 工作区状态与禁止事项

当前工作区已有大量用户修改和未跟踪实验产物。下一会话开始时必须先运行
`git status --short`，保留全部现有改动，不得执行`git reset --hard`、`git checkout --`
或清理未跟踪文件。

禁止事项：

- 不覆盖`models/qm9_pretrained.pt`；
- 不覆盖Stage 1/2及归因CV产物；
- 不重新随机生成Test；
- 不用Test做early stopping、step选择、超参数选择或模型挑选；
- 不使用BN重校准；
- 不只挑表现最好的单个seed报告；
- 不根据下一次Test结果反向修改方案后再次测试。

## 11. 关键参考文件

- `scripts/models/qac_finetune_stage3_reinit_head.py`：唯一正式训练、门禁、Test与候选入口；
- `src/qac_gap/training/qac_stage3_utils.py`：固定Test身份、XLogP合并与确定性排名工具；
- `tests/test_qac_finetune_stage3_reinit_head.py`：训练协议与Test门禁测试；
- `tests/test_qac_stage3_utils.py`：固定Test和候选排名测试；
- `docs/QAC_PRE_STAGE3_ARCHIVE_20260802.md`：Stage 1/2与派生检查归档清单。

## 12. 完成交付定义（v4.0.1 已满足）

只有同时满足以下条件才算下一阶段完成：

1. 新Stage 3脚本及必要测试/运行时审计完成；
2. 5个最终模型均按上述唯一CV胜出协议训练并保存；
3. Test门禁审计通过后统一完成24分子评估；
4. 报告R2、MAE、RMSE的mean +/- sample SD及每seed结果；
5. 保存五个seed对全部378候选的预测；
6. 按`XLogP <= 5`报告候选Gap mean +/- SD、top-5频率及三个指定分子的排名稳定性；
7. 完整报告如实说明目标是否达到，以及固定Test不是首次完全盲测这一限制。

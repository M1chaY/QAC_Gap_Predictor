# QAC HOMO–LUMO Gap 迁移学习完整操作报告

报告日期：2026-08-02

项目：`QAC_Gap_Predictor`

发布版本：`4.0.1`

正式迁移协议：`stage3_pretrained_encoder_reinitialized_head_v1`

## 1. 报告范围

本报告按实际执行顺序记录从 QM9 源域数据处理、模型结构与超参数确定、源域预训练，到 QAC 目标域数据构建、Stage3 迁移学习、固定 Test 评估、候选预测和氯化盐/溴化盐 CAS 约束筛选的正式操作与最终产物。

报告不记录代码审查过程、调试过程、失败方案、临时实验、替代方案比较或中间尝试。图像绘制尚未执行，因此本报告仅记录可供后续作图使用的数据产物。

## 2. 完成状态

| 环节 | 状态 | 正式结果或产物 |
| --- | --- | --- |
| QM9 原始数据准备与清洗 | 已完成 | `data/qm9.csv`、`data/qm9_prepared.joblib` |
| QM9 图数据构建 | 已完成 | 28,790 个有效分子图 |
| GNN 超参数确定 | 已完成 | `configs/qm9_optuna_best.json` |
| QM9 正式预训练 | 已完成 | `models/qm9_pretrained.pt` |
| QAC 金值标签与图数据构建 | 已完成 | `data/qac.csv`、`data/qac_prepared.joblib` |
| 固定 24 分子 Test 清单 | 已完成 | `data/manifests/qac_fixed_test_24.csv` |
| Stage3 五 Seed 迁移训练 | 已完成 | 5 个 checkpoint 与 5 份 history |
| Test 门禁与一次性评估 | 已完成 | 五 Seed Test 指标及逐分子预测 |
| 378 个 QAC 候选预测 | 已完成 | 五 Seed 候选预测与聚合表 |
| XLogP 约束排名 | 已完成 | 185 个 `XLogP <= 5` 候选进入排名池 |
| Cl/Br CAS 约束 Top5 | 已完成 | 逐 Seed Top5 与五 Seed 入选率 |
| 结果图像 | 待完成 | 当前未生成 PNG、SVG、PDF 或 TIFF 图 |

结论：迁移学习的训练、评估和候选筛选闭环已经完成；当前剩余的正式展示工作是根据现有 CSV/JSON 产物绘图。

## 3. 端到端正式流程

```text
QM9 原始数据
  -> 身份规范化与清洗
  -> 三维构象、图特征和全局描述符
  -> 70%/15%/15% 固定划分
  -> 超参数确定
  -> QM9 正式预训练 checkpoint
  -> 保留预训练 GAT 编码器
  -> 重置 QAC 回归头
  -> 100 个 QAC 开发样本全量微调（5 Seeds）
  -> 五 checkpoint 通过 Test 门禁
  -> 固定 24 分子 Test 一次性评估
  -> 378 个候选五 Seed 预测
  -> XLogP <= 5 筛选
  -> 氯化盐/溴化盐有效 CAS 筛选
  -> CAS 约束 Top5 与入选频率
```

## 4. 统一分子表示与模型输入

QM9 和 QAC 使用同一套分子图契约，以保证源域预训练参数可以直接迁移到目标域。

### 4.1 三维构象

- 化学后端：RDKit `2026.03.4`。
- 显式加氢后使用 ETKDGv3 生成三维构象。
- 使用固定嵌入种子保证确定性。
- 几何优化优先使用 MMFF94；必要时回退 UFF；训练图要求优化收敛。
- 图中保存未经中心化的绝对三维坐标，沿用正式数据指纹对应的 legacy 表示。

### 4.2 节点、边和全局特征

每个原子包含 9 个节点特征：

1. C、H、O、N 四维原子类型指示；
2. 三维坐标 `x/y/z`；
3. 形式电荷；
4. RDKit 杂化类型编码。

每条边包含 1 个键特征：键级 `bond_order`。

每个分子包含 3 个全局描述符：

- 分子量 `MolWt`；
- 严格定义的可旋转键数；
- BertzCT 结构复杂度。

正式图模式为 `legacy_xyz_bond_order_v1`。由于使用绝对坐标，该模式本身不具备严格的平移/旋转不变性；本项目保持该表示不变，以维持 QM9 与 QAC 的模型和数据兼容性。

## 5. QM9 源域数据准备

正式数据准备入口：

```bash
python scripts/data/prepare_qm9.py
```

### 5.1 清洗规则

- 仅保留 H、C、N、O 元素。
- 使用 RDKit canonical isomeric SMILES 作为分子身份。
- 保留 E/Z 双键立体信息。
- 排除原子手性和轴手性结构。
- 要求分子式在规范化前后保持一致。
- 要求规范化结构为中性。
- canonical SMILES 重复组整组排除，不从冲突标签中任意选择一个值。

### 5.2 样本数量

| 数据阶段 | 样本数 |
| --- | ---: |
| QM9 源样本 | 130,831 |
| 元素过滤后 | 128,908 |
| SMILES 解析后 | 127,140 |
| 手性过滤后 | 31,101 |
| 分子式检查后 | 29,360 |
| 电荷检查后 | 29,144 |
| 去除重复身份后 | 28,939 |
| 成功构建训练图 | 28,790 |

共有 149 个已清洗分子未能生成满足正式收敛要求的三维图，因此最终源域训练集为 28,790 个分子图。完整处理统计保存在 `data/qm9_curation_report.json`。

源域图数据 SHA-256：

```text
5a9b67eb1b03def8a1714740d57bba00803e853874890041e0e88027c79c22ec
```

## 6. 模型结构与超参数确定

### 6.1 模型结构

正式模型为带键特征的 GAT 回归网络：

- 3 层 GATConv 编码器；
- 每层 GAT 后接 BatchNorm 和 ELU；
- 图级表示由 global mean pooling 与 global max pooling 拼接得到；
- 图级表示再拼接 3 个全局分子描述符；
- 3 层 MLP 回归头；
- 线性单输出层预测 HOMO–LUMO Gap。

正式模型共有 49,617 个参数。

### 6.2 正式超参数确定操作

入口：

```bash
python scripts/models/optuna_gnn_framework.py
```

固定设置：

- 数据划分：70% train、15% validation、15% test；
- 划分和训练随机种子：42；
- batch size：64；
- 每个搜索项最多训练 200 epochs；
- validation early stopping patience：30；
- 搜索器：Optuna TPE；
- 搜索总数：200；
- 完成 64，剪枝 136，失败 0；
- 最佳项编号：96。

最终采用的超参数：

| 参数 | 值 |
| --- | --- |
| GAT dimensions | `[48, 128, 128]` |
| MLP dimensions | `[80, 16, 112]` |
| Attention heads | `8` |
| Dropout | `0.1` |
| Learning rate | `0.0031079033694069694` |
| Weight decay | `1.4412619866456982e-05` |

正式配置保存在 `configs/qm9_optuna_best.json`。

## 7. QM9 正式预训练

入口：

```bash
python scripts/models/gnn_pretrain_onqm9.py
```

### 7.1 数据划分

| 集合 | 样本数 |
| --- | ---: |
| Train | 20,153 |
| Validation | 4,318 |
| Test | 4,319 |

三个集合使用 seed 42 的固定 `RandomState` 排列生成，身份互斥。

### 7.2 训练设置

- 优化器：AdamW；
- batch size：64；
- 最大 epochs：1,000；
- early stopping patience：50；
- 学习率调度：`ReduceLROnPlateau`，factor 0.5，patience 20，最低学习率 `1e-6`；
- checkpoint 选择标准：最低 validation MAE；
- 终止方式：early stopping；
- 实际完成：246 epochs；
- 最佳 epoch：196；
- 保存状态：恢复后的最佳 validation checkpoint；
- 训练用时：1,799.26 s。

### 7.3 最佳 checkpoint 性能

| 集合 | R² | MAE (eV) | RMSE (eV) |
| --- | ---: | ---: | ---: |
| Train | 0.975964 | 0.126873 | 0.181220 |
| Validation | 0.971443 | 0.142072 | 0.195910 |
| Test | 0.969193 | 0.143024 | 0.203046 |

正式预训练模型：`models/qm9_pretrained.pt`

模型 SHA-256：

```text
444a8b5ea99e660f8328b97dc8d099d5ca4aab00fe304f80e0d1389a09b46a35
```

训练 history、快照指标和逐样本预测保存在 `models/params/`。

## 8. QAC 目标域数据准备

正式入口：

```bash
python scripts/data/prepare_qac.py
python scripts/data/prepare_qac_labels.py
python scripts/data/prepare_graphs.py
```

### 8.1 候选与 PubChem 元数据

- 枚举烷基季铵阳离子候选；
- 使用 PubChem 验证阳离子 CID；
- 清理后得到 378 个具有正 CID 的候选；
- 按 CID 查询分子量、分子式、复杂度、可旋转键数和 XLogP；
- 候选元数据分别保存在 `data/qac/dataset_qac_c20_with_cid_cleaned.csv` 和 `data/qac/dataset_qac_c20_with_cid_with_props.csv`。

### 8.2 DFT 金值数据

- 从只读表 `data/qac/qac_gap.xlsx` 提取 SMILES 和 DFT Gap；
- 仅保留经过验证的 QAC SMILES 和有限、非负 Gap；
- 生成严格两列表 `data/qac.csv`；
- 金值样本数：124；
- Gap 范围：5.721–10.096 eV；
- 平均 Gap：7.505331 eV。

`data/qac.csv` 的 MD5 为：

```text
5e7525a5f6897431774b18244fe63eb3
```

### 8.3 QAC 图数据

124 个金值分子使用与 QM9 完全一致的三维构象、节点特征、键特征和全局描述符流程转换为 `data/qac_prepared.joblib`。

QAC 图数据 SHA-256：

```text
7e89920778a50abd254afc0373bf0ba4713d497ab10346b58f3da6688bf172de
```

## 9. 固定 QAC 开发集与 Test

固定 Test 清单：`data/manifests/qac_fixed_test_24.csv`。

- 开发集：100 个分子；
- Test：24 个分子；
- 两集合完全互斥；
- Test 身份由 SMILES 和 Gap 清单固定，不在 Stage3 中重新随机生成；
- 固定清单 SHA-256：`8e5cf7aa189f86d2e189de50213464154c5b251cf49f3fd47ac974c49edd9f30`。

Stage3 训练过程中不构造 Test DataLoader，不使用 Test 进行 early stopping、训练步数选择、超参数选择或模型挑选。

固定 Test 的结果应解释为预注册协议下的确认性评估，不表述为首次完全盲测。

## 10. Stage3 正式迁移协议

配置：`configs/qac_stage3_v1.json`。

### 10.1 输入预检

训练前执行：

```bash
python scripts/models/qac_finetune_stage3_reinit_head.py --preflight
```

预检验证以下 6 个不可变输入的 SHA-256：

| 输入 | SHA-256 |
| --- | --- |
| QAC 图数据 | `7e89920778a50abd254afc0373bf0ba4713d497ab10346b58f3da6688bf172de` |
| QM9 预训练 checkpoint | `444a8b5ea99e660f8328b97dc8d099d5ca4aab00fe304f80e0d1389a09b46a35` |
| 固定 Test manifest | `8e5cf7aa189f86d2e189de50213464154c5b251cf49f3fd47ac974c49edd9f30` |
| 候选 CSV | `e797f5a8643c0b4108d05b88a3153d2af2cd0e2c4bda384faa1092e8862f8e4a` |
| DFT 金值 Excel | `d1c92ff00cec072a826a0fa590b47009297020c44f958abc6564232a55085c1f` |
| PubChem 属性 CSV | `4c9fea7eb6869003c2a79d32fa35844be4a09ba5a24dadb41c2c9db4a8ada732` |

本次 preflight 通过，确认开发集 100、锁定 Test 24。

### 10.2 参数初始化与迁移方式

每个 Seed 均从同一个哈希锁定的 QM9 checkpoint 开始：

- 保留全部 GAT 层参数；
- 保留 GAT BatchNorm 的仿射参数与 running statistics；
- 重置全部 MLP 层；
- 重置 MLP BatchNorm；
- 重置最终线性输出层；
- 使用开发集目标均值残差校准输出 bias；
- 训练结束后再次执行一次开发集 bias 校准。

微调采用策略 A，即 GAT 编码器与回归头全部参与梯度更新。

### 10.3 BatchNorm 策略

训练期间所有 BatchNorm 模块保持 eval 状态：

- running mean/variance 固定；
- BatchNorm 仿射参数仍可训练；
- 不执行训练后的 BN running-statistics 重校准。

### 10.4 优化设置

| 项目 | 值 |
| --- | --- |
| Seeds | `42, 123, 456, 789, 2024` |
| Optimizer | AdamW |
| Loss | MAE / L1 |
| Batch size | 8 |
| Learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Optimizer steps | 每 Seed 精确 1,000 |
| 数据增强 | 无 |
| Early stopping | 无 |

100 个开发样本在 batch size 8 下每完整 epoch 有 13 个 optimizer steps。因此每个 Seed 的正式 history 为：

- 前 76 个 epochs：每个 13 steps；
- 第 77 个部分 epoch：12 steps；
- 总计：`76 × 13 + 12 = 1,000` steps。

### 10.5 正式训练命令

```powershell
C:\Users\41315\.conda\envs\gnn_env\python.exe -u scripts/models/qac_finetune_stage3_reinit_head.py 2>&1 | Tee-Object -FilePath artifacts/stage3/qac_stage3_reinit_head_run.log
```

进程正常结束，退出码为 0。

## 11. 五 Seed 训练结果

| Seed | 开发集 MAE (eV) | Checkpoint SHA-256 |
| ---: | ---: | --- |
| 42 | 0.143764 | `379a2e91e596967d10a2829c04b47fedc8a179890d0019e45a8720de7045f8f3` |
| 123 | 0.168290 | `e81e9ea4bc54235c940750dfa332fe6f961c6fbe1d7aa998405cf739e52eeec7` |
| 456 | 0.128317 | `7abfcd5cc5dd548633d326c12ad5426555cefb81a73c87d006ef4dad5283b426` |
| 789 | 0.127420 | `194cd6d744ca425da93049ae70fff0e15920883c5330311fe5a2e07409c56b8c` |
| 2024 | 0.119859 | `b4200bcd8a0e0162683fb0bf642483eae833ec9a56f5bbb6394d05e03696e976` |

每个 checkpoint 均保存模型状态、模型配置、源域数据集信息、初始化规则、训练 Seed、开发/Test 索引、输入哈希、优化设置、bias 校准值和开发集指标。

## 12. Test 门禁与一次性评估

在访问固定 Test 前，程序要求以下条件同时满足：

1. 五个指定 Seed 的 checkpoint 全部存在且互不重复；
2. 五份训练 history 全部存在；
3. 每份 history 均为 77 个 epochs、累计恰好 1,000 optimizer steps；
4. checkpoint 内协议、输入哈希、数据索引、模型配置和训练设置一致；
5. 五个 checkpoint 均可严格加载。

门禁通过后写入 `test_gate_audit.json`，随后先登记 Test 评估意图，再对五个 checkpoint 各执行一次固定 24 分子 Test 评估。完成状态写入 `test_evaluation_record.json`。

## 13. 固定 24 分子 Test 结果

### 13.1 各 Seed 指标

| Seed | R² | MAE (eV) | RMSE (eV) |
| ---: | ---: | ---: | ---: |
| 42 | 0.885899 | 0.192346 | 0.233570 |
| 123 | 0.863634 | 0.206013 | 0.255342 |
| 456 | 0.913915 | 0.156306 | 0.202878 |
| 789 | 0.926020 | 0.139605 | 0.188074 |
| 2024 | 0.917066 | 0.154120 | 0.199130 |

### 13.2 五 Seed 汇总

标准差使用 sample SD，即 `ddof=1`。

| 指标 | Mean ± SD | Min | Max | 目标 | 结果 |
| --- | ---: | ---: | ---: | --- | --- |
| R² | 0.901307 ± 0.025859 | 0.863634 | 0.926020 | > 0.8 | 达到 |
| MAE (eV) | 0.169678 ± 0.028104 | 0.139605 | 0.206013 | < 0.25 | 达到 |
| RMSE (eV) | 0.215799 ± 0.027807 | 0.188074 | 0.255342 | < 0.30 | 达到 |

三个预设 Test 目标全部达到，并且五个单独 Seed 均满足三个阈值。

## 14. QAC 候选预测与基础排名

五个 Stage3 checkpoint 分别对同一批 378 个已验证 QAC 阳离子进行预测：

- 378 个候选均成功生成预测图；
- 构象失败数为 0；
- 每个 Seed 均保存 378 行预测；
- 只允许 `XLogP <= 5` 的候选进入排名；
- 有效排名池包含 185 个候选；
- 以 predicted Gap 升序排名；
- Gap 相同时使用 SMILES 确定性破同分；
- 每个 Seed 恰好选出 5 个候选；
- 聚合表保存五 Seed 的预测均值、sample SD、排名均值、排名范围和 Top5 频率。

三个指定候选的基础排名稳定性：

| 候选 | XLogP | Predicted Gap mean ± SD (eV) | 排名 mean ± SD | 范围 | 原始 Top5 频率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| N6111 | 2.60 | 6.506401 ± 0.101318 | 16.00 ± 2.12 | 14–19 | 0% |
| N8111 | 4.20 | 6.278478 ± 0.066396 | 5.00 ± 0.71 | 4–6 | 80% |
| N9111 | 5.00 | 5.986485 ± 0.097813 | 1.00 ± 0.00 | 1–1 | 100% |

## 15. 氯化盐/溴化盐 CAS 约束 Top5

### 15.1 判定规则

在 `XLogP <= 5` 的基础上增加以下约束：

- 将季铵阳离子分别构造为氯化盐和溴化盐 SMILES；
- 查询 PubChem 对应盐结构及其同义词；
- 只接受符合 CAS 格式且通过末位校验码验证的编号；
- 氯化盐或溴化盐至少一个具有有效 CAS，即判定该候选满足 CAS 条件；
- 按每个 Seed 的原始预测排名依次查询，直到获得第 5 个 CAS 合格候选；
- 对所有可能排在第 5 名之前的候选完成查询，从而严格确定 CAS 约束 Top5。

该操作共覆盖 38 个五 Seed 排名前缀中的去重候选。此范围足以严格确定每个 Seed 的 Cl/Br CAS 约束 Top5，不声称完成 378 个候选的全量 CAS 普查。

“具有有效 CAS”仅表示 PubChem 同义词中存在通过格式和校验位验证的编号，不等同于已经核实供应商现货、采购渠道、纯度或交期。

### 15.2 原始 Top5 的 CAS 命中率

- 五 Seed 共 25 个原始 Top5 槽位，其中 9 个具有有效 Cl/Br CAS；
- 槽位命中率：`9/25 = 36.0%`；
- 原始 Top5 共涉及 6 个去重候选，其中 2 个具有有效 Cl/Br CAS；
- 去重候选命中率：`2/6 = 33.3%`。

### 15.3 CAS 约束后的 Top5 入选频率

| 候选 | CID | XLogP | Predicted Gap mean ± SD (eV) | 原排名均值（范围） | 五 Seed 入选率 | Chloride CAS | Bromide CAS |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| N9111 | 37620 | 5.00 | 5.986485 ± 0.097813 | 1.00（1–1） | 100% | 58828-83-4 | 1943-11-9 |
| N8111 | 24950 | 4.20 | 6.278478 ± 0.066396 | 5.00（4–6） | 100% | 10108-86-8 | 2083-68-3 |
| N6111 | 84774 | 2.60 | 6.506401 ± 0.101318 | 16.00（14–19） | 100% | 29801-86-3 | 2650-53-5 |
| Index 401 | 11411485 | 4.80 | 6.733437 ± 0.102068 | 22.60（22–23） | 100% | — | 13028-73-4 |
| Index 12 | 9022 | 2.10 | 6.779891 ± 0.090871 | 25.00（24–26） | 80% | 26119-36-8 | 150-98-1 |
| Index 242 | 14389559 | 4.30 | 6.903433（单次入选） | 27.00（27–27） | 20% | 62977-86-0 | — |

前四个候选在五个 Seed 中全部入选。第五个名额由 Index 12 和 Index 242 分担：Index 12 入选 4 次，Index 242 入选 1 次。

## 16. 正式产物清单

### 16.1 配置和输入

- `configs/qm9_optuna_best.json`
- `configs/qac_stage3_v1.json`
- `data/qm9_prepared.joblib`
- `data/qac_prepared.joblib`
- `data/manifests/qac_fixed_test_24.csv`
- `data/qac/dataset_qac_c20_with_cid_cleaned.csv`
- `data/qac/dataset_qac_c20_with_cid_with_props.csv`
- `data/qac/qac_gap.xlsx`

### 16.2 源域模型和记录

- `models/qm9_pretrained.pt`
- `models/params/qm9_pretrain_history.csv`
- `models/params/qm9_pretrain_history.npz`
- `models/params/qm9_pretrain_metrics.json`
- `models/params/qm9_pretrain_predictions.csv`
- `models/params/qm9_pretrain_snapshot_metrics.csv`

### 16.3 Stage3 checkpoint 和训练记录

- `artifacts/stage3/qac_stage3_reinit_head/checkpoints/qac_finetuned_stage3_reinit_head_seed_42.pt`
- `artifacts/stage3/qac_stage3_reinit_head/checkpoints/qac_finetuned_stage3_reinit_head_seed_123.pt`
- `artifacts/stage3/qac_stage3_reinit_head/checkpoints/qac_finetuned_stage3_reinit_head_seed_456.pt`
- `artifacts/stage3/qac_stage3_reinit_head/checkpoints/qac_finetuned_stage3_reinit_head_seed_789.pt`
- `artifacts/stage3/qac_stage3_reinit_head/checkpoints/qac_finetuned_stage3_reinit_head_seed_2024.pt`
- `artifacts/stage3/qac_stage3_reinit_head/training_history_seed_*.csv`
- `artifacts/stage3/qac_stage3_reinit_head_run.log`

### 16.4 Test 与 Stage3 汇总

- `artifacts/stage3/qac_stage3_reinit_head/test_gate_audit.json`
- `artifacts/stage3/qac_stage3_reinit_head/test_evaluation_record.json`
- `artifacts/stage3/qac_stage3_reinit_head/locked_test_metrics_by_seed.csv`
- `artifacts/stage3/qac_stage3_reinit_head/locked_test_predictions_seed_*.csv`
- `artifacts/stage3/qac_stage3_reinit_head/stage3_summary.json`
- `artifacts/stage3/qac_stage3_reinit_head/stage3_report.md`

### 16.5 候选预测与 CAS 约束结果

- `artifacts/stage3/qac_stage3_reinit_head/predictions/qac_candidates_seed_*.csv`
- `artifacts/stage3/qac_stage3_reinit_head/predictions/qac_candidate_prediction_summary.csv`
- `artifacts/stage3/qac_stage3_reinit_head/predictions/qac_top5_selection_frequency.csv`
- `artifacts/stage3/qac_stage3_reinit_head/predictions/qac_target_rank_stability.csv`
- `artifacts/stage3/qac_stage3_reinit_head/predictions/qac_ranked_chloride_bromide_cas.csv`
- `artifacts/stage3/qac_stage3_reinit_head/predictions/qac_chloride_bromide_cas_top5_by_seed.csv`
- `artifacts/stage3/qac_stage3_reinit_head/predictions/qac_chloride_bromide_cas_top5_frequency.csv`
- `artifacts/stage3/qac_stage3_reinit_head/predictions/qac_chloride_bromide_cas_top5_summary.json`
- `artifacts/stage3/qac_stage3_reinit_head/predictions/qac_chloride_bromide_cas_top5_report.md`

## 17. 最终结论与剩余工作

本项目已经完成正式迁移学习所需的全部计算环节：统一数据表示、QM9 源域预训练、QAC 目标域五 Seed 全量微调、固定 Test 门禁与评估、候选预测、XLogP 筛选以及 Cl/Br CAS 约束 Top5。

最终模型在固定 24 分子 Test 上取得五 Seed 平均 `R² = 0.901307`、`MAE = 0.169678 eV`、`RMSE = 0.215799 eV`，三个预设目标全部达到。CAS 约束后，N9111、N8111、N6111 和 Index 401 的五 Seed 入选率均为 100%。

按本报告界定的正式迁移学习范围，当前剩余工作仅为结果可视化与版面输出。绘图可直接使用已经生成的训练 history、QM9 预测、固定 Test 逐分子预测、候选预测聚合表和 Cl/Br CAS Top5 表，无需重新训练或再次访问固定 Test。

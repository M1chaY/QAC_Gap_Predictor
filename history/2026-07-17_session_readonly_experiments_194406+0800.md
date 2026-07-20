# QAC Gap Predictor — 本会话只读实验与审计总报告

生成时间：2026-07-17 19:44:06 +08:00（Asia/Shanghai）  
覆盖日期：2026-07-16 至 2026-07-17  
项目：`E:\Github\QAC_Gap_Predictor`

## 1. 报告范围

本报告汇总本会话中所有用于决策的只读检查、对照实验、分布分析、兼容性验证和回归测试。对数据或代码的实际修改只作为实验背景记录，不把它们误称为只读实验。

最终采用的生产约束如下：

- QM9 仅保留 H/C/N/O。
- 排除原子中心、轴向、潜在及显式 `@/@@` 原子立体信息。
- 保留双键、三键及合法 E/Z 信息。
- 要求 SMILES 规范化前后分子式一致且总电荷为零。
- 同一规范 SMILES 的完整重复组全部排除，不任意挑选一个 gap。
- QM9 与 QAC 使用相同 RDKit 描述符定义和相同 SMILES→3D→图流程。
- 模型输入保持论文原方案：节点 9 维、边 1 维、全局描述符 3 维。
- RDKit 固定为 `2026.3.4`；运行时实际版本为 `2026.03.4`。

## 2. 按日期时间记录

### 2026-07-16 23:41–23:53 — 原始派生数据归档与重复来源审计

#### 2.1 归档完整性

只读盘点确认归档前共有 388 个派生数据文件，总大小 16,564,081 bytes。原始 QAC 输入继续保留在活动目录：

- `data/qac/qac_gap.xlsx`  
  SHA-256：`d1c92ff00cec072a826a0fa590b47009297020c44f958abc6564232a55085c1f`
- `data/qac/dataset_qac_c20.csv`  
  SHA-256：`3e85bc65e1778e78d2e7a05e845f98156eae2c360572f721716382e0e9611e44`

证据：`history/2026-07-16_before_qm9_data_refactor/MANIFEST.md`

#### 2.2 论文前 QM9 训练数据中的重复与泄漏

对归档 CSV/joblib 中实际用于模型的 metadata 进行只读统计：

| 指标 | 论文前归档数据 |
|---|---:|
| CSV 行数 | 30,937 |
| 模型图数量 | 30,902 |
| 唯一 SMILES | 30,786 |
| 重复 SMILES 组 | 111 |
| 重复额外行 | 116 |
| 非中性图 | 3,358 |
| 随机划分后跨集合 SMILES（seed 42） | 54 |

结论：

- 重复不是原始 QM9 中简单的逐行复制，而是不同源记录经过历史 SMILES 转换后落到相同规范身份。
- 相同 SMILES 可进入不同 train/validation/test 集，形成身份泄漏。
- 历史 SMILES round trip 还产生了公式变化或带电结构，因此重复、分子式和电荷问题具有共同的规范化来源。

证据：

- `history/2026-07-16_before_qm9_data_refactor/qm9_training_data_comparison.json`
- `history/2026-07-16_before_qm9_data_refactor/qm9_training_data_comparison.md`

### 2026-07-17 00:34–00:49 — Optuna 框架只读验证与旧 study 基线

对超参数脚本进行代码路径和测试审计，检查了：

- 训练/验证/测试拆分是否固定；
- trial 之间随机种子是否可重复；
- GAT 每层维度是否满足多头注意力整除条件；
- edge feature 是否真正传入模型；
- pruning、epoch early stopping 和 search-level early stopping 是否区分；
- SQLite study 恢复时是否校验数据集 SHA-256 与搜索空间签名；
- best config 是否在搜索过程中自动保存；
- test set 是否只在搜索完成后用于最终评估。

旧 study 的只读基线：

| 指标 | 旧 study |
|---|---:|
| 启动时间 | 2026-07-17T00:44:59.497941 |
| 数据样本 | 27,076 |
| 数据 SHA-256 | `29aea99fabc21e9769a51ab918b11447f5a3847a665e1a8677403c9b43ba643c` |
| 节点/边/全局维度 | 9 / 1 / 3 |
| trial 总数 | 114 |
| completed / pruned / failed | 54 / 60 / 0 |
| 最佳 validation MAE | 0.141626 |

旧最佳结构为 GAT `32→112→96`、MLP `128→128→112→128→16`、8 heads、dropout 0.1、学习率 0.0053029。该结果仅适用于旧 27,076 条数据，不能与最终数据的 trial 混用。

证据：

- `models/params/optuna_search_report.md`
- `models/params/optuna_best_config.json`
- `models/params/optuna_qm9_study.db`
- `tests/test_optuna_framework.py`

### 2026-07-17 09:55–10:49 — 预训练、微调与 QAC 数据流只读审计

#### 2.3 模型脚本

代码级检查确认或促成以下决定：

- 模型构造必须显式记录并传递 `num_edge_features`。
- checkpoint 必须保存节点、边和全局特征维度。
- 微调脚本保留用户在 SI 中说明的“100 条全训练 + 标准五折折中”方案，不改为外层五折测试。
- 基础微调策略合并入统一脚本，冻结/部分解冻/全解冻、差分学习率和增强策略改为可选项。
- 多种子和重复种子脚本只作为稳定性补充，不修改论文主流程。
- 测试集稳定性可通过更换固定 seed 或重复独立划分报告，但不能在观察测试结果后选择最优划分。

证据：

- `scripts/models/gnn_pretrain_onqm9.py`
- `scripts/models/gnn_finetune_onqac.py`
- `scripts/models/gnn_finetune_onqac_multiseed.py`
- `scripts/models/gnn_finetune_repeated_seeds.py`
- `tests/test_finetune_strategies.py`
- `tests/test_training_safety.py`

#### 2.4 QAC 生成、验证和金值合并顺序

只读追踪确认真实流程应为：

1. 组合生成 6,063 个候选 SMILES；
2. PubChem CID 验证仍保持 6,063 行及逐条状态；
3. 清洗得到 378 个已验证唯一候选；
4. 后续人工 DFT 金值只按规范 SMILES 合并；
5. 最终训练金值表仅保留 `SMILES` 和 `gap`，共 124 条。

当前只读计数：

| 阶段 | 行数 | 唯一 SMILES |
|---|---:|---:|
| 生成候选 | 6,063 | 6,063 |
| CID 状态表 | 6,063 | 6,063 |
| CID 清洗后 | 378 | 378 |
| DFT 金值训练表 | 124 | 124 |

结论：PubChem 分子量、复杂度、CAS 等字段不应反向决定 DFT 金值表内容；QAC 金值源文件不被修改。

### 2026-07-17 12:10–13:00 — RDKit 描述符版本与 QM9/QAC 一致性实验

#### 2.5 RDKit 版本对照

使用独立 demo 脚本按历史定义重算描述符，确认性质值变化来自表示和调用定义，而不是 gap 金值变化。

对照结论：

- QAC 124 条在统一 RDKit 定义下描述符保持一致。
- 对旧 27,111 条 QM9 表，MolWt 与 BertzCT 的差异主要是浮点尾差。
- `num_rotatable_bonds` 有 11,234 条变化，主要来自显式氢表示及 terminal OH/NH 对历史默认调用的影响。
- 因此统一改为在去显式氢的同一分子表示上计算：
  - `Descriptors.MolWt`
  - `CalcNumRotatableBonds(..., Strict)`
  - `GraphDescriptors.BertzCT`

该实验促成 RDKit 固定版本和 descriptor schema 版本写入 joblib provenance。

证据：

- `scripts/dataset_preparation/demo_rdkit_descriptor_version.py`
- `src/molecule/features.py`
- `tests/test_molecular_descriptors.py`
- `tests/test_rdkit_reproducibility.py`

### 2026-07-17 13:00–14:01 — SMILES、元素、手性与 E/Z 全量只读投影

对官方 PyG QM9 源数据 130,831 条进行不写出训练文件的全量投影。

早期投影结果：

- 只允许 H/C/N/O；
- 排除潜在和已指定原子/轴向手性；
- 保留双键、三键和 E/Z；
- 预计化学筛选后约 28,979 条；
- 其中约 1,914 条带 E/Z 信息；
- QAC 的未指定潜在手性不用于过滤其 124 条 DFT 金值，因为 QAC gap 对应未拆分立体异构体的实验/计算身份。

后续全量生成发现 RDKit 对 40 个对称桥环体系保留 `@/@@` 标签，但 `FindPotentialStereo` 返回空。只读检查显示这些记录仍包含显式原子立体标记，因此过滤规则补充为：只要 atom chiral tag 非 `CHI_UNSPECIFIED` 就排除。最终训练数据中 `@` 记录为 0。

证据：

- `src/molecule/identity.py`
- `tests/test_smiles_identity.py`
- `tests/test_qm9_curation.py`

### 2026-07-17 16:39–17:06 — 3D 图表示原型、回退和兼容性实验

#### 2.6 未采用的平移/旋转不变原型

曾只读验证一个候选图 schema：

- 节点由 9 维改为 10 维；
- 边由 1 维改为 11 维；
- xyz 从节点特征移到 `Data.pos`；
- 边加入键类型 one-hot、E/Z 标记和优化键长；
- 刚体平移/旋转后模型特征保持不变；
- E 与 Z 可由边特征显式区分；
- QAC 124/124 构象成功；
- 当时 57 项测试通过。

该方案科学上更规范，但会导致旧 checkpoint 输入不兼容，并可能使论文数字发生大范围变化。用户决定返修阶段不采用，该原型随后完整回退。

#### 2.7 恢复论文原输入的逐值兼容性

回退后只读验证：

- 新旧图均为节点 9 维、边 1 维；
- 双键、三键继续以 bond order 2.0、3.0 表示；
- xyz 继续位于节点特征，不进行质心平移；
- MMFF/UFF 上限恢复为历史 200 iterations。

对 QAC 124 条逐图比较：

- 122 条最初逐值相同；
- 2 条因临时使用 500 iterations 而出现坐标差异；
- 恢复 200 iterations 后，124/124 的节点与边特征均与现有 QAC joblib 逐值完全一致；
- 失败数为 0。

结论：最终方案保持论文模型输入和 QAC 数据完全兼容。

证据：

- `src/molecule/graph_converter.py`
- `src/molecule/builder.py`
- `tests/test_graph_geometry.py`

### 2026-07-17 17:08–17:54 — QM9 全量生成过程中的只读诊断与最终对比

#### 2.8 第一次全量运行异常诊断

第一次运行在第 125 个图附近触发 RDKit：

`Invariant Violation: bad direction in linearSearch`

只读检查确认：

- 异常来自单个 `EmbedMolecule`，而不是全局数据损坏；
- 进程退出前旧 `qm9.csv`、joblib、rejected 和 report 的时间戳与大小均未改变；
- 修复策略是把 RDKit 单分子 RuntimeError 记为该次嵌入失败，继续后续固定 seed；
- 不允许一个异常分子中断整个数据集。

证据：

- `history/2026-07-17_before_qm9_legacy_graph_rerun/qm9_rerun.stderr.log`
- `history/2026-07-17_before_qm9_legacy_graph_rerun/qm9_rerun.stdout.log`

#### 2.9 中间版本与显式手性漏检

第二次运行得到 28,830 个图。只读新增样本审计发现：

- 相对旧 27,076 图，exact old-only 为 83，exact new-only 为 1,837；
- new-only 中 1,796 条为合法 E/Z；
- 另有 40 条包含 `@/@@`，但 RDKit 潜在手性接口未报告；
- 1 条为通过新增固定 seed 恢复的非 E/Z 环炔。

这 40 条按用户要求排除，第二次结果被标记为中间产物，不作为最终训练数据。

#### 2.10 最终 QM9 化学筛选和图生成

最终阶段计数：

| 阶段 | 数量 |
|---|---:|
| 官方源样本 | 130,831 |
| H/C/N/O 元素过滤后 | 128,908 |
| SMILES 可解析后 | 127,140 |
| 手性过滤后 | 31,101 |
| 分子式一致后 | 29,360 |
| 中性结构后 | 29,144 |
| 排除 100 个完整重复组、205 行后 | 28,939 |
| 3D 图成功 | 28,790 |
| 3D 嵌入失败 | 149 |

拒绝原因：

| 原因 | 数量 |
|---|---:|
| 原子/轴向/潜在/显式手性 | 96,039 |
| 非 H/C/N/O | 1,923 |
| SMILES 无法解析 | 1,768 |
| 规范化后分子式变化 | 1,741 |
| 规范化后带电 | 216 |
| 完整重复规范 SMILES 组 | 205 |

最终完整性：

- CSV、joblib 和 metadata 均为 28,790 条；
- 唯一 SMILES 28,790；
- 重复组 0；
- 非中性图 0；
- 非有限图 0；
- graph.y 与 metadata.gap 一致；
- 随机划分跨集合 SMILES 0；
- 节点/边/全局维度 9/1/3；
- 训练表 `@/@@` 记录 0；
- 训练表显式 E/Z 记录 1,796；
- CSV 与 joblib MD5 校验通过。

最终 QM9 joblib SHA-256：

`5a9b67eb1b03def8a1714740d57bba00803e853874890041e0e88027c79c22ec`

#### 2.11 相对两个历史基线的分布对比

相对论文前归档：

| 指标 | 论文前 | 最终 |
|---|---:|---:|
| 模型图 | 30,902 | 28,790 |
| 唯一 SMILES | 30,786 | 28,790 |
| 重复额外行 | 116 | 0 |
| 非中性图 | 3,358 | 0 |
| Gap mean | 6.117175 | 6.125026 |
| Gap median | 6.021880 | 6.024601 |
| Gap std | 1.195448 | 1.165718 |

相对 2026-07-16 中间清洗版：

| 指标 | 中间版 | 最终 |
|---|---:|---:|
| 模型图 | 27,076 | 28,790 |
| 净变化 | — | +1,714 |
| old-only | — | 83（全部为显式手性） |
| new-only | — | 1,797（1,796 E/Z + 1 个恢复环炔） |
| Gap mean | 6.154300 | 6.125026 |
| Gap median | 6.043649 | 6.024601 |

结论：相对论文前数据，Gap 均值仅变化 +0.007851 eV，中位数仅变化 +0.002721 eV；分布中心几乎不变，但重复、带电结构和划分泄漏被消除。

证据：

- `data/qm9_curation_report.json`
- `history/2026-07-16_before_qm9_data_refactor/qm9_training_data_comparison.md`
- `history/2026-07-17_before_qm9_legacy_graph_rerun/qm9_training_data_comparison.md`

### 2026-07-17 19:36–19:37 — 149 条构象失败专项只读实验

对 149 条记录逐条进行结构分类、替代嵌入和能量对照。

互斥结构类别：

| 类别 | 数量 |
|---|---:|
| 八元环内显式 E/Z | 105 |
| 九元环 E/Z + 环炔 | 11 |
| 九元环炔，无 E/Z | 7 |
| 四环桥连/稠合芳香体系 | 26 |

共同特征：

- 149 个 SMILES 全部唯一；
- 138 条含 9 个重原子，11 条含 8 个重原子；
- 重复和非有限 gap 均为 0；
- 占化学筛选后集合 0.515%。

只读对照：

1. 删除 atom/bond stereo annotation：
   - 116/116 环内 E/Z 记录可嵌入并经 MMFF94 收敛；
   - 该操作改变立体身份，因此不能作为生产修复。
2. 关闭 ETKDG basic knowledge 和 torsion priors：
   - 44/44 环炔/桥连稠环及重叠类别可嵌入并收敛；
   - relaxed-prior MMFF94 energy 中位数为 67.269843；
   - 固定 seed 抽取的 500 条正常训练样本中位数为 5.425310，95% 分位为 51.064181；
   - 强制构象整体落在异常高张力区域。

Gap 影响：

| 指标 | 失败 149 条 | 最终训练集 |
|---|---:|---:|
| mean | 6.072650 | 6.125026 |
| median | 6.171542 | 6.024601 |
| std | 0.786788 | 1.165718 |
| range | 3.904834–7.801505 | 0.669400–13.736308 |

失败集均值相对训练集仅为 -0.052376 eV。结论是保持排除：完整恢复要么删除 E/Z 身份，要么对极少数样本启用不一致的无化学先验构象策略。

证据：

- `history/2026-07-17_before_qm9_legacy_graph_rerun/qm9_graph_failure_audit.csv`
- `history/2026-07-17_before_qm9_legacy_graph_rerun/qm9_graph_failure_audit.json`
- `history/2026-07-17_before_qm9_legacy_graph_rerun/qm9_graph_failure_audit.md`
- `scripts/dataset_preparation/audit_qm9_graph_failures.py`

## 3. QAC 最终只读兼容性快照

| 指标 | 当前 QAC |
|---|---:|
| DFT 金值 | 124 |
| 图数量 | 124 |
| 唯一 SMILES | 124 |
| 节点/边维度 | 9 / 1 |
| 构象成功 | 124/124 |
| 与旧 QAC joblib 节点和边逐值一致 | 124/124 |

QAC joblib SHA-256：

`7e89920778a50abd254afc0373bf0ba4713d497ab10346b58f3da6688bf172de`

## 4. 回归测试时间线

| 阶段 | 测试结果 |
|---|---:|
| 描述符与早期数据管线 | 51 项通过 |
| 不变图原型 | 57 项通过 |
| 恢复 legacy 9/1 图 | 56 项通过 |
| RDKit embedding exception 回归 | 57 项通过 |
| 显式 `@/@@` 漏检修复后最终状态 | 58 项通过 |

最终测试命令：

`C:\Users\41315\.conda\envs\gnn_env\python.exe -m unittest discover -s tests -p "test_*.py" -q`

## 5. 本会话决策总结

1. 不改变论文模型输入结构；保留节点 9 维、边 1 维。
2. 双键和三键保留，合法 E/Z 保留；原子/轴向/潜在及显式 `@/@@` 手性排除。
3. QAC DFT 金值文件只保留 SMILES 与 gap，不让 PubChem 属性反向污染金值。
4. QM9/QAC 描述符统一由固定 RDKit 版本计算。
5. 完整重复组全部排除，避免 target 任意选择和跨 split 身份泄漏。
6. 149 条高约束构象失败保持排除，不引入第二套特殊构象规则。
7. 旧 Optuna study 对应旧数据 SHA-256，必须归档；最终 28,790 条数据应创建全新 study。

## 6. 后续 Optuna 启动约束

新 study 启动前必须确认：

- 使用最终 `data/qm9_prepared.joblib`；
- dataset SHA-256 为  
  `5a9b67eb1b03def8a1714740d57bba00803e853874890041e0e88027c79c22ec`；
- 节点/边/全局维度为 9/1/3；
- 旧 DB、旧 best config、旧 report、旧 trials 和旧 log 完整归档；
- 新 SQLite DB 中 existing trials 必须为 0；
- study signature 必须记录最终 dataset SHA-256；
- 不复用旧 trial，也不把旧 best value 作为新 study 的已完成 trial。

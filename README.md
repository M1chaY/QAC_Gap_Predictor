# QAC Gap Predictor

一个面向季铵盐阳离子（quaternary ammonium cation，QAC）的 HOMO–LUMO 能隙预测项目。项目将分子 SMILES 转为带 3D 构象的分子图，先在 **QM9** 小分子数据集上训练图神经网络（GNN），再迁移学习到 QAC 数据，以预测候选 QAC 的能隙（单位：eV）。

项目同时包含 QAC 结构枚举、PubChem 数据校验、数据集构建、模型训练、批量预测和候选物可视化流程。

## 项目做什么

```text
QM9 原始数据 ──> 分子描述符 / 分子图 ──> GAT 预训练模型
                                              │
QAC 枚举与 PubChem 校验 ──> QAC 图数据 ────────┤
                                              v
                                      QAC 微调模型
                                              │
待预测 QAC（SMILES + 描述符） ────────────────> 能隙预测
                                              │
                                  XlogP / CAS / 能隙筛选与作图
```

模型 `GapPredictionGNN` 使用带键类型特征的 GAT（Graph Attention Network）编码分子图；对节点嵌入执行全局均值池化和最大池化，并拼接三个分子级描述符后由 MLP 回归能隙。

- 节点特征：C/H/O/N one-hot、3D 坐标、形式电荷、杂化类型（9 维）
- 边特征：键级（1 维，双向边）
- 全局特征：分子量、可旋转键数、Bertz 复杂度
- 训练指标：MAE、RMSE、R²

## 仓库中的现成数据与模型

仓库保留原始输入、当前 QM9 清洗产物和历史模型。2026-07-16 数据重构前的派生数据已整体归档，模型与训练脚本未重跑：

| 文件 | 内容 |
| --- | --- |
| `data/qm9/raw/` | PyG 下载的官方 QM9 原始文件 |
| `data/qm9.csv` | 27,111 条通过化学身份检查的 QM9 样本 |
| `data/qm9_prepared.joblib` | 28,790 个供 PyTorch Geometric 加载的 QM9 图 |
| `data/qm9_curation_report.json` | 各筛选阶段、拒绝原因和构图结果计数 |
| `data/qm9_rejected.csv` | 被排除 QM9 记录及逐条原因 |
| `data/qac/qac_gap.xlsx`、`data/qac/dataset_qac_c20.csv` | 保留的原始 QAC 输入 |
| `history/2026-07-16_before_qm9_data_refactor/` | 重构前 QM9/QAC 派生数据及新旧对比报告 |
| `models/qm9_pretrained.pt` | QM9 预训练检查点 |
| `models/qac_finetuned.pt` | 统一 QAC 微调检查点（策略记录在 checkpoint 中） |
| `models/qac_c20_gap.csv` | QAC 批量预测输出 |
| `models/params/optuna_best_config.json` | 已搜索到的最佳模型配置与 QM9 验证/测试结果 |

当前 200-trial Optuna 最佳配置使用 3 层 GAT（48/128/128 维）、8 个注意力头和 3 层 MLP（80/16/112 维）。在最终 28,790 条 QM9 数据上重新预训练并回滚到最低验证 MAE 的 epoch 196 后，测试集 MAE 为 0.1430 eV、R² 为 0.9692。作为隔离 demo，最早基于 30,902 条数据搜索出的旧配置也在相同当前数据、划分和种子上重新训练；其测试集 MAE 为 0.1643 eV。完整对比见 `models/comparisons/qm9_pretrain_old_vs_new/comparison.md`。

## 环境安装

推荐使用 Python 3.10 或 3.11，并先按本机 PyTorch/CUDA 版本安装 PyTorch 与 PyTorch Geometric；两者的安装组合依赖操作系统和 CUDA 版本，请以各自官方安装说明为准。

```bash
git clone <repository-url>
cd QAC_Gap_Predictor
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install optuna openpyxl
```

`requirements.txt` 覆盖核心运行依赖；`optuna` 用于超参数搜索，`openpyxl` 用于读写 Excel 数据，因此在执行相应脚本前需要额外安装。RDKit 在某些平台使用 Conda 安装更稳定，例如：

```bash
conda install -c conda-forge rdkit
```

所有命令均应从仓库根目录执行，以保证 `src` 包和相对路径可被正确解析。

## 推荐工作流

### 1. 构建或校验 QAC 数据集（可选）

`scripts/dataset_preparation/dataset_qac_workflow.py` 是交互式工作流，用于枚举内置烷基片段空间中的 C20 QAC、查询 PubChem CID、清洗明确存在的结构、按CID获取属性并查询卤化盐CAS。网络错误与“数据库不存在”分开记录，所有网络阶段均支持断点续查。

```bash
python scripts/dataset_preparation/dataset_qac_workflow.py
```

它会写入 `data/qac/`，其中 `mol_files/` 保存由 SMILES 生成的 3D MOL 文件。该流程依赖网络访问 PubChem。

QM9 的抽取、清洗和 joblib 构建由一个可复现入口完成：

```bash
python scripts/dataset_preparation/dataset_qm9_workflow.py
```

该流程保留历史研究范围（排除 F，并排除 canonical SMILES 中带 `@`、`/`、`\` 的记录），然后要求源原子组成与 canonical 分子式一致、canonical 分子净形式电荷为零，并整组排除重复 canonical SMILES。输出包括清洗 CSV、拒绝清单、计数报告和模型兼容的 joblib。

### 2. 生成训练所需图数据

QM9 工作流已直接生成 `data/qm9_prepared.joblib`；兼容入口 `input_qm9_foundation.py` 执行同一流程：

```bash
python scripts/input_preparation/input_qm9_foundation.py
```

QAC 金值派生表先由已验证候选和只读DFT工作簿生成：

```bash
python scripts/input_preparation/input_qac_foundation.py
```

输出 `data/qac.csv` 严格只有 `SMILES` 和 `gap` 两列。再运行交互式图数据准备脚本，由当前RDKit统一计算描述符并生成joblib：

```bash
python scripts/input_preparation/input_graph_preparation.py
```

输入文件至少应含有 `SMILES` 和 `gap` 两列。若未提供 `mol_weight`、`num_rotatable_bonds`、`bertz_ct`，脚本会用 RDKit 自动计算。输出是一个 joblib 文件，内部保存 PyG `Data` 图对象、有效行元数据和列名信息。

### 3. 搜索超参数并在 QM9 上预训练

```bash
python scripts/models/optuna_gnn_framework.py
python scripts/models/gnn_pretrain_onqm9.py
python scripts/models/plot_pretrain_results.py
```

超参数搜索固定随机种子 42，按 70%/15%/15% 划分唯一 SMILES 的 QM9，并以验证集 MAE 为目标。每个 trial 与最佳配置复训使用隔离的随机状态；剪枝 trial 不参与搜索早停。搜索结果写入 `models/params/optuna_best_config.json`，完整 trial 分别保存在 `optuna_qm9_study.db` 和 `optuna_trials.csv`。报告将搜索阶段最佳 MAE 与最佳配置复训后的验证 MAE 分开记录；预训练检查点和训练历史分别写入 `models/qm9_pretrained.pt` 与 `models/params/qm9_pretrain_history.npz`。

预训练会逐轮刷新 `qm9_pretrain_history.csv` 和
`qm9_pretrain_progress.json`，并分别保存最后一轮与回滚到最低验证 MAE
checkpoint 的 Train/Val/Test 指标。旧超参数复现实验与正式流程隔离：

```bash
python scripts/models/demo/legacy_optuna_pretrain.py
python scripts/models/compare_qm9_pretrains.py
```

### 4. 在 QAC 数据集上微调

统一微调入口：

```bash
python scripts/models/gnn_finetune_onqac.py
```

脚本提供六个常用预设；默认保留原增强版的 C 策略和双增强：

```bash
python scripts/models/gnn_finetune_onqac.py --preset baseline
python scripts/models/gnn_finetune_onqac.py --preset all_trainable_augmented
python scripts/models/gnn_finetune_onqac.py --preset head_only
python scripts/models/gnn_finetune_onqac.py --preset head_only_augmented
python scripts/models/gnn_finetune_onqac.py --preset last_gat_plus_head
python scripts/models/gnn_finetune_onqac.py --preset last_gat_plus_head_augmented
```

冻结策略为 A（全部参数）、B（仅 MLP 头部）或 C（最后一层 GAT 加 MLP 头部）。坐标噪声与节点掩码可通过 `--coord-noise-std` 和 `--node-mask-ratio` 独立覆盖，因此也支持仅开启一种增强。统一产物保存为 `models/qac_finetuned.pt`，实际策略、增强强度和随机种子均记录在 checkpoint 中。

使用当前种子 42 和另外 4 个种子重复训练默认迁移策略：

```bash
python scripts/models/gnn_finetune_onqac_multiseed.py
```

默认种子为 42、123、456、789、2024。各次模型及历史会以 `seed_<数值>` 后缀分别保存，跨种子结果写入 `models/params/qac_finetune_multiseed_results.csv`，均值和标准差写入 `models/params/qac_finetune_multiseed_summary.json`。也可通过 `--seeds` 指定其他种子。

仓库当前的上述两个汇总文件包含 20 个随机种子的实验结果，并按测试集 RMSE 从低到高排列。

对筛选出的种子执行重复稳定性实验：

```bash
python scripts/models/gnn_finetune_repeated_seeds.py
```

当前重复实验选择 21、42、666、1337、456，每个种子汇总 5 次结果。逐次结果保存至 `models/params/qac_finetune_repeated_seed_results.csv`，按平均测试 RMSE 排序的种子级统计保存至 `models/params/qac_finetune_repeated_seed_summary.json`。

### 5. 批量预测并汇总结果

预测脚本读取CID验证后的候选全集 `data/qac/dataset_qac_c20_with_cid_cleaned.csv` 和微调模型。DFT Excel只提供可用的 `SMILES, gap` 金值；候选描述符由当前RDKit重新计算：

```bash
python scripts/models/prediction.py
python scripts/data/merge_qac_results.py
```

三维构象采用固定seed的ETKDG和确定性随机坐标回退。预测结果默认写入 `models/qac_c20_gap.csv`；合并脚本以 SMILES 为一对一键，与含属性/CAS的QAC基础表左连接，生成 `data/qac_results.csv` 和漏匹配报告。

### 6. 可视化候选物

```bash
python scripts/models/prediction_plot.py
```

该脚本绘制 XlogP 与最终能隙（优先真实 `gap`，缺失时使用 `predicted_gap`）的散点图，保存到 `data/qac_plot.png`。图中会突出同时满足 XlogP ≤ 5、存在至少一个卤化盐 CAS、且能隙最小的 3 个候选物。

## 目录说明

```text
QAC_Gap_Predictor/
├── data/                         # 原始数据、预处理表、图数据及 QAC 结构文件
│   └── qac/                      # QAC 枚举、PubChem 校验结果、Excel 能隙表、MOL 文件
├── models/                       # 预训练/微调权重、参数、训练历史和图表
├── notebook/                     # 结果分析、比较和报告 Notebook
├── scripts/
│   ├── dataset_preparation/      # QM9/QAC 数据集构建与结构生成
│   ├── input_preparation/        # CSV/Excel 到图数据的准备入口
│   ├── models/                   # 搜索、训练、微调、预测、绘图
│   └── data/                     # 预测结果合并
└── src/
    ├── data/                     # QM9 与 QAC 数据抽取、清洗、校验、预处理
    ├── dataset/                  # 特征流水线、数据划分、joblib 数据集封装
    ├── molecule/                 # RDKit 3D 构象、图转换和分子描述符
    ├── model/                    # GAT 模型、训练、评估、可视化和微调工具
    └── io/                       # 文件加载、校验、校验和、结果保存
```

## 注意事项

- 能隙预测值是模型估计，适合用于候选物排序和筛选，不能替代量子化学计算或实验测量。
- 3D 构象由 RDKit 在运行时生成；随机种子虽固定，跨 RDKit、PyTorch 或 CUDA 版本的结果仍可能略有差异。
- `prediction.py` 统一读取 `qac_finetuned.pt`；具体冻结和增强策略可从 checkpoint 的 `finetune_info` 追溯。
- `scripts/input_preparation/input_graph_preparation.py` 是交互式脚本；子目录旧 README 中展示的命令行参数形式并不适用于当前实现。

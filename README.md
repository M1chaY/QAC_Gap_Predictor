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

仓库已包含一次完整运行的中间产物和结果，可直接用于阅读或复现实验：

| 文件 | 内容 |
| --- | --- |
| `data/qm9.csv` | 30,937 条 QM9 预处理样本 |
| `data/qm9_prepared.joblib` | 供 PyTorch Geometric 加载的 QM9 图数据 |
| `data/qac.csv` | 124 条带能隙标签的 QAC 微调样本 |
| `data/qac_prepared.joblib` | QAC 图数据 |
| `data/qac_results.csv` | 377 条 QAC 的合并结果（含 PubChem 属性、CAS、真实或预测能隙） |
| `models/qm9_pretrained.pt` | QM9 预训练检查点 |
| `models/qac_finetuned.pt`、`models/qac_finetuned_enhanced.pt` | QAC 微调检查点 |
| `models/qac_c20_gap.csv` | QAC 批量预测输出 |
| `models/params/optuna_best_config.json` | 已搜索到的最佳模型配置与 QM9 验证/测试结果 |

当前保存的 Optuna 最佳配置使用 3 层 GAT（96/112/96 维）、8 个注意力头和 5 层 MLP；对应记录的 QM9 测试集 MAE 为 0.1828 eV、R² 为 0.9536。该结果是仓库内历史产物，并非本 README 生成时重新训练得到的结果。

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

`scripts/dataset_preparation/dataset_qac_workflow.py` 是交互式工作流，用于生成 C20 以内的 QAC、查询 PubChem CID 和属性、查询卤化盐 CAS，并清理与校验数据。

```bash
python scripts/dataset_preparation/dataset_qac_workflow.py
```

它会写入 `data/qac/`，其中 `mol_files/` 保存由 SMILES 生成的 3D MOL 文件。该流程依赖网络访问 PubChem。

QM9 的抽取与预处理也提供了交互式入口：

```bash
python scripts/dataset_preparation/dataset_qm9_workflow.py
```

### 2. 生成训练所需图数据

仓库已有 `*.prepared.joblib` 文件时可跳过。若重新构建，可先生成标准 CSV：

```bash
python scripts/input_preparation/input_qm9_foundation.py
python scripts/input_preparation/input_qac_foundation.py
```

再运行交互式图数据准备脚本，并按提示输入 CSV/Excel 路径、输出路径、SMILES 列名和目标列名：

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

超参数搜索固定随机种子 42，按 70%/15%/15% 划分 QM9，并以验证集 MAE 为目标。搜索结果写入 `models/params/optuna_best_config.json`；预训练检查点和训练历史分别写入 `models/qm9_pretrained.pt` 与 `models/params/qm9_pretrain_history.npz`。

### 4. 在 QAC 数据集上微调

基础版微调：

```bash
python scripts/models/gnn_finetune_onqac.py
```

增强版微调：

```bash
python scripts/models/gnn_finetune_onqac_enhanced.py
```

两者均基于 QM9 检查点，使用 5 折交叉验证。增强版额外支持选择性解冻（默认最后一层 GAT 加回归头）以及坐标噪声和节点掩码增强。产物分别保存为 `models/qac_finetuned.pt` 和 `models/qac_finetuned_enhanced.pt`，训练记录在 `models/params/`。

使用当前种子 42 和另外 4 个种子重复训练增强版模型：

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

基础预测脚本读取 `data/qac/qac_gap.xlsx` 和 `models/qac_finetuned.pt`，向输出表添加 `predicted_gap`：

```bash
python scripts/models/prediction.py
python scripts/data/merge_qac_results.py
```

预测结果默认写入 `models/qac_c20_gap.csv`；合并脚本以 SMILES 为键，与已校验的 QAC 基础表左连接，生成 `data/qac_results.csv`。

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
- 当前 `prediction.py` 使用基础微调权重 `qac_finetuned.pt`。如需用增强权重预测，应在脚本中将模型路径改为 `qac_finetuned_enhanced.pt`，并确认其检查点格式兼容。
- `scripts/input_preparation/input_graph_preparation.py` 是交互式脚本；子目录旧 README 中展示的命令行参数形式并不适用于当前实现。

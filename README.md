# QAC Gap Predictor

当前版本：`4.0.1`

面向季铵盐阳离子（QAC）的 HOMO-LUMO Gap 小型迁移学习项目。项目先用
QM9 训练带键特征的 GAT 编码器，再按固定 Stage3 协议迁移到 QAC 数据，
最后对 PubChem 验证后的候选物进行预测和排序。

```text
PyG QM9 -> 身份清洗 -> 严格3D构象/分子图 -> Optuna -> QM9预训练
                                                        |
QAC枚举 -> PubChem验证 -> DFT标签 -> 分子图 ------------> Stage3迁移学习
                                                        |
                                      候选预测 + XLogP约束排名
                                                        |
                                      Cl/Br CAS约束Top5
```

## v4.0.1 完成状态

正式迁移学习计算已经完成：QM9 预训练、QAC Stage3 五种子全量微调、固定
24 分子 Test 门禁与一次性评估、378 个候选预测、`XLogP <= 5` 排名，以及
氯化盐/溴化盐有效 CAS 约束 Top5 均已有结果。固定 Test 的五种子均值为
`R² = 0.901307`、`MAE = 0.169678 eV`、`RMSE = 0.215799 eV`，三个预设目标
全部达到。

当前剩余工作是使用既有 CSV/JSON 结果绘图，无需重新训练或再次访问固定
Test。完整操作与结果见：

- `reports/QAC_TRANSFER_LEARNING_COMPLETE_OPERATIONS_20260802.md`
- `artifacts/stage3/qac_stage3_reinit_head/stage3_report.md`（本地运行产物）
- `artifacts/stage3/qac_stage3_reinit_head/predictions/qac_chloride_bromide_cas_top5_report.md`（本地运行产物）

## 模型与数据契约

- 节点特征：C/H/O/N one-hot、3D 坐标、形式电荷、杂化类型，共 9 维。
- 边特征：键级，共 1 维。
- 全局特征：分子量、可旋转键数、Bertz 复杂度，共 3 维。
- 训练构象只接受固定 seed 流程中坐标有效且力场收敛的结果。
- 预测候选可使用带状态记录的扩展构象回退，但不会反向改变训练数据。
- Stage3 使用固定 24 分子 Test 清单；Test 在五个训练 checkpoint 全部门禁
  通过前不可访问。

详细规则见：

- `src/qac_gap/data/qm9/README.md`
- `src/qac_gap/data/qac/README.md`
- `src/qac_gap/molecule/README.md`
- `reports/QAC_STAGE3_HANDOFF_20260802.md`
- `reports/QAC_TRANSFER_LEARNING_COMPLETE_OPERATIONS_20260802.md`

## 安装

推荐 Python 3.11。先按照本机 CUDA 环境安装匹配的 PyTorch/PyG，再安装本
项目依赖和 editable 包：

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

editable 安装是正式运行方式；脚本不再修改 `sys.path`，源码包名为
`qac_gap`，而不是 `src`。

## 可复现工作流

### 1. 准备 QM9

```bash
python scripts/data/prepare_qm9.py
```

PyG 的 GB 级下载/cache 位于 `data/qm9/`，只保存在本机。正式输出包括：

- `data/qm9.csv`
- `data/qm9_rejected.csv`
- `data/qm9_curation_report.json`
- `data/qm9_prepared.joblib`
- 对应的 `.md5.json`

### 2. 准备 QAC

```bash
python scripts/data/prepare_qac.py
python scripts/data/prepare_qac_labels.py
python scripts/data/prepare_graphs.py
```

第一条命令负责枚举以及可恢复的 CID、属性、CAS 查询；第二条命令从只读
DFT 表生成 `data/qac.csv`；第三条命令生成 `data/qac_prepared.joblib`。
v4.0.1 的最终候选筛选仅使用氯化盐和溴化盐 CAS；按五种子排名前缀查询到
每个 Seed 的第 5 个 CAS 命中即可严格确定 Top5，不要求全量 378 候选 CAS 普查。

### 3. Optuna 搜索和 QM9 预训练

```bash
python scripts/models/optuna_gnn_framework.py
python scripts/models/gnn_pretrain_onqm9.py
```

正式预训练读取 `configs/qm9_optuna_best.json`，基准 checkpoint 写入
`models/qm9_pretrained.pt`。新搜索和训练的数据库、日志、history、预测及
指标统一写入 `artifacts/`，默认不提交 Git。

### 4. Stage3 正式迁移学习

```bash
python scripts/models/qac_finetune_stage3_reinit_head.py --preflight
python scripts/models/qac_finetune_stage3_reinit_head.py
```

协议由 `configs/qac_stage3_v1.json` 定义，包括输入路径、六项 SHA-256、五个
训练 seed、1000 optimizer steps、BN 策略及输出位置。固定 Test 清单位于
`data/manifests/qac_fixed_test_24.csv`。运行结果写入
`artifacts/stage3/qac_stage3_reinit_head/`。

v4.0.1 已完成上述正式运行。五个 checkpoint、训练 history、门禁记录、Test
预测、候选预测和聚合报告均保存在该本地 artifact 目录。

### 5. 预测、合并与绘图

```bash
python scripts/models/prediction.py --model <checkpoint.pt>
python scripts/data/merge_qac_results.py
python scripts/models/prediction_plot.py
```

输出默认位于 `artifacts/predictions/`。Stage3 自身也会在五种子 Test 门禁
通过后生成候选预测与稳定性报告。

当前仓库尚未生成正式结果图。绘图时应直接读取已保存的 history、Test
逐分子预测、候选聚合表和 Cl/Br CAS Top5 表，不应重新训练 Stage3。

## 项目结构

```text
configs/                    # 人工维护、可版本化的训练/协议配置
data/
  manifests/               # 固定数据划分清单
  qac/                     # QAC生成和PubChem/DFT输入
models/                    # 需要版本化的基准checkpoint
reports/                   # 交接、搜索及归档说明
scripts/
  data/                    # 薄数据入口
  models/                  # 薄搜索/训练/预测入口
src/qac_gap/
  data/                    # QM9/QAC领域清洗与流水线
  dataset/                 # 图数据、joblib和确定性划分
  molecule/                # 身份、构象、描述符和图转换
  model/                   # GNN和checkpoint schema
  training/                # Optuna、预训练、微调和Stage3协议
  inference/               # 候选预测、排序和结果合并
  reporting/               # 指标图与运行报告
  io/                      # 完整性、序列化和日志
tools/audits/              # 非主流程历史/诊断工具
tests/                     # 单元和协议回归测试
artifacts/                 # 本地运行产物，Git忽略
```

## 重要边界

- 能隙预测用于候选筛选，不能替代量子化学计算或实验测量。
- 数据清洗、图 schema、固定 Test 和 checkpoint 来源都需要保留哈希与版本。
- Optuna 搜索随机性、训练随机性和数据划分随机性分别记录，不应混为一个 seed。
- `tools/audits/` 不属于正式复现主链；历史输入必须显式提供。
- Stage1/2 派生尝试已在本机归档，正式迁移学习入口只有 Stage3。

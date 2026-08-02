# QM9 数据处理模块

该模块从 PyTorch Geometric 的官方 QM9 数据构建可审计、模型兼容的训练数据。

## 当前主流程

`pipeline.prepare_qm9_training_data()` 依次执行：

1. 通过 `loader.py` 下载或读取官方 QM9 数据；
2. 排除含 F 的分子，保留项目历史上的无立体标记范围；
3. 使用项目原有的 RDKit 去显式氢和 canonical SMILES 转换；
4. 比较源原子序列分子式与 canonical 分子式，排除转换中化学组成发生变化的记录；
5. 排除 canonical 分子净形式电荷非零的记录；
6. 对重复 canonical SMILES 整组排除，不任意选择其中一个 gap；
7. 计算分子量、可旋转键数和 Bertz 复杂度；
8. 沿用项目现有 3D 构象及图特征代码生成 joblib。

每条记录保留 `qm9_idx`、QM9 名称、源 SMILES、源分子式、canonical SMILES、canonical 分子式和电荷，便于追溯。

## 拒绝原因与审计产物

清洗不会静默丢弃记录。被排除的样本写入 `data/qm9_rejected.csv`，其中
`rejection_reason` 记录具体原因。当前主要原因包括：

- 原子范围或立体化学不符合项目范围；
- 缺少源 SMILES，或 SMILES 不能规范化；
- 源原子序列分子式与 canonical 分子式不一致；
- canonical 分子净形式电荷不为零；
- 描述符或图构建失败；
- canonical SMILES 重复组。重复组整组排除，不挑选任意一个 gap。

`data/qm9_curation_report.json` 保存逐阶段数量、拒绝原因计数、重复组统计、
清洗策略和输出路径。`data/qm9.csv.md5.json` 与
`data/qm9_prepared.joblib.md5.json` 用于确认正式输入没有发生漂移。GitHub
复现流程不依赖 PyG 下载得到的 GB 级原始目录；运行工作流时由 PyG 在本地
下载或复用缓存。

## 训练数据与预测数据的构象边界

正式 QM9/QAC 图数据调用 `src.molecule.builder` 的严格构象流程：仅接收坐标
有效且力场优化收敛的构象。预测候选使用的扩展回退不会反向用于训练数据
清洗，避免改变正式数据集指纹。具体规则见 `src/qac_gap/molecule/README.md`。

## 主要文件

| 文件 | 功能 |
| --- | --- |
| `loader.py` | 下载/加载 PyG QM9 |
| `curation.py` | 化学身份检查、筛选和重复组处理 |
| `pipeline.py` | CSV、拒绝清单、报告和 joblib 的完整流水线 |
| `preprocessor.py` | 分子描述符计算（由主流程复用） |
| `extractor.py`、`atom_filter.py`、`smiles_converter.py` | 保留的早期分步接口 |

## 运行

从仓库根目录执行：

```bash
python scripts/data/prepare_qm9.py
```

正式输出：

- `data/qm9.csv`
- `data/qm9_rejected.csv`
- `data/qm9_curation_report.json`
- `data/qm9_prepared.joblib`
- 与上述正式产物对应的 `.md5.json`

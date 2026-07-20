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
python scripts/dataset_preparation/dataset_qm9_workflow.py
```

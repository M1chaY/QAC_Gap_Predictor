# molecule - 分子处理模块

提供分子的 3D 构建、图转换和特征计算功能。本目录同时定义训练数据清洗
和候选预测之间的构象接受边界。

## 文件说明

| 文件 | 功能 |
| ---- | ---- |
| `identity.py` | SMILES 身份规范化及立体化学检查 |
| `builder.py` | 确定性 3D 嵌入、力场优化和状态记录 |
| `graph_converter.py` | 分子转 PyG 图数据 |
| `features.py` | 全局分子特征计算 |
| `structure_generator.py` | MOL 文件生成 |

## 训练数据的严格构象规则

`build_3d_mol_with_details()` 用于正式数据集构建：

1. 规范化 SMILES 并补全氢原子；
2. 使用固定 seed 的 ETKDGv3 嵌入，失败时按固定 fallback seed 顺序重试；
3. 优先 MMFF94，参数不完整或失败时尝试 UFF；
4. 最多优化 200 次；
5. 只有坐标有限且力场明确收敛的构象才会返回。

嵌入失败、坐标无效或未收敛都会返回可审计状态，不会把不合格构象放入
QM9/QAC 正式训练数据。构象 schema 和运行时 RDKit 版本会进入数据集来源
信息，用于检测环境或特征定义漂移。

## 候选预测的扩展回退

`build_3d_mol_for_prediction_with_status()` 只用于对新候选进行预测。它先执行
上述严格流程；严格流程失败后，才会增加固定 seed、把优化上限延长到 2000，
并在所有收敛方案都失败时允许坐标有效但未收敛的构象。此时状态包含
`ACCEPTED_VALID_NONCONVERGED_FOR_PREDICTION`。

该回退不能用于生成或清洗训练数据，否则会改变数据集成员、图特征和既有
哈希。训练数据与预测候选使用不同入口是有意设计，而不是两套等价接口。

## 使用示例

```python
from qac_gap.molecule.builder import (
    build_3d_mol,
    build_3d_mol_for_prediction_with_status,
)
from qac_gap.molecule.graph_converter import mol_to_graph

# 正式数据集：只返回严格收敛构象
mol = build_3d_mol("CCO")
graph = mol_to_graph(mol, gap=5.0)

# 新候选预测：允许带状态的扩展回退
candidate_mol, status = build_3d_mol_for_prediction_with_status(
    "CCCCCCCCCCCCCCCCC[N+](C)(C)C"
)
```

相关回归测试位于 `tests/test_graph_geometry.py`。

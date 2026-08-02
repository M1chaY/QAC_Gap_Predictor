# QAC 数据集处理模块

当前项目版本：`4.0.1`。

提供季铵离子 (QAC) 化合物的生成、验证和清洗功能。

本目录的 README 同时作为 QAC 数据清洗规则的长期说明。一次性实验、
查询日志和中间检查结果不属于清洗规则，不应作为复现主流程的依赖。

## 文件说明

| 文件 | 功能 |
| ---- | ---- |
| `smiles_builder.py` | 季铵离子SMILES构建 |
| `alkyl_groups.py` | 烷基基团生成 |
| `generator.py` | 化合物生成器类 |
| `molecule_validator.py` | 分子结构验证 |
| `pubchem_query.py` | 带状态、重试和错误区分的PubChem查询 |
| `step1_cid.py` | Step 1: 可恢复CID验证 |
| `step2_properties.py` | Step 2: 按已验证CID查询属性 |
| `step3_halide_cas.py` | Step 3: 可恢复卤化盐CAS查询与校验位过滤 |
| `pubchem_pipeline.py` | 完整验证流水线 |
| `statistics.py` | 统计信息和CSV保存 |
| `cleaner.py` | 数据集清洗 |

## 当前数据清洗流程

标准顺序如下：

```text
生成唯一 SMILES
  -> Step 1：PubChem CID 验证
  -> Clean：仅保留明确存在且 CID 有效的结构
  -> Step 2：按 CID 查询化合物属性
  -> Step 3：查询四种卤化盐并校验 CAS
```

### Step 1：CID 验证

`step1_cid.py` 为每个唯一、非空 SMILES 保存 CID 及查询状态：

| 状态 | 含义 | 后续处理 |
| ---- | ---- | -------- |
| `FOUND` | PubChem 返回正整数 CID | 可进入清洗 |
| `NOT_FOUND` | PubChem 明确返回不存在 | 从模型数据中排除 |
| `INVALID_INPUT` | SMILES 输入无效 | 从模型数据中排除 |
| `QUERY_ERROR` 或空状态 | 网络、限流或服务异常 | 保留并在下次运行重试 |

网络错误不会被解释成“化合物不存在”。默认 `require_complete=True` 时，
只要还有未解决查询，流程就会报错并阻止清洗。并行查询结果按原始行索引
写回，不会改变生成数据集的顺序。

### Clean：确定性保留规则

`cleaner.py` 的保留条件只有：

```text
pubchem_status == FOUND and cid > 0
```

清洗前要求 SMILES 非空且唯一。清洗后 CID 也必须唯一；如果多个生成
SMILES 指向同一 CID，程序会报错，不会静默选择其中一条。旧版仅含 CID
的中间文件会按“正 CID = FOUND、CID 0 = NOT_FOUND”转换，空 CID 仍视为
待查询。

### Step 2：属性查询与恢复

`step2_properties.py` 直接使用已经验证的正 CID 查询属性，不再用 SMILES
重新搜索。只有 `property_status == COMPLETE` 的记录视为完成，其余状态在
下次运行时继续查询。

恢复旧 CSV 时以 SMILES 为键，并要求新旧文件的 SMILES 集合完全一致。
PubChem 属性列可能同时出现数值、文本和空值，因此恢复后统一使用
`object` dtype；这是对 pandas 3 严格赋值规则的兼容处理，不改变最终 CSV
中的属性值。

### Step 3：CAS 校验

`step3_halide_cas.py` 分别查询 chloride、bromide、iodide 和 fluoride 盐。
只接受同时满足 CAS 格式及校验位规则的号码。形似 CAS 但校验失败的数字
同义词会被丢弃并计入 `*_CAS_discarded_numeric_synonyms`，不会写入正式
CAS 字段。每种盐的失败单元格可独立恢复查询。

`step3_halide_cas.py` 仍保留四种卤化盐的通用查询能力。v4.0.1 的最终
Stage3 候选结果只把 chloride 和 bromide 纳入筛选条件，并按每个 Seed 的
预测排名查询到第 5 个有效 CAS 命中为止。该排名前缀足以严格确定 Cl/Br
CAS 约束 Top5，不把未完成的全候选 CAS 查询作为正式数据资产。

## 断点续查与完整性产物

- 各步骤按固定间隔写入 CSV，`KeyboardInterrupt` 时也会保存当前进度。
- 恢复时以 SMILES 集合验证输入身份，防止把另一批数据的结果混入当前运行。
- 每个正式 CSV 旁会生成 `.md5.json`，记录文件哈希、行数、完成状态和关键
  拒绝计数。
- `QUERY_ERROR` 表示尚未获得结论；它与明确的 `NOT_FOUND` 不等价。

关键行为由 `tests/test_qac_pipeline.py` 覆盖，包括查询错误不被误删、旧文件
兼容、重复 CID 拒绝、属性 dtype 恢复以及 CAS 校验位过滤。

## 使用示例

### 生成化合物

```python
from qac_gap.data.qac.generator import QACGenerator
from qac_gap.data.qac.statistics import print_statistics

generator = QACGenerator(max_carbons=20)
compounds, distribution = generator.generate_compounds()
print_statistics(compounds, distribution)
```

### 保存并验证

```python
from qac_gap.data.qac.pubchem_pipeline import run_full_validation_pipeline
from qac_gap.data.qac.statistics import save_compounds_to_csv

# 保存基础数据
save_compounds_to_csv(compounds, "data/qac/output.csv", max_carbons=20)

# 运行完整验证流水线
run_full_validation_pipeline("data/qac/output.csv", verbose=True)
```

### 分步验证

```python
from qac_gap.data.qac.cleaner import clean_qac_dataset
from qac_gap.data.qac.step1_cid import step1_validate_cid
from qac_gap.data.qac.step2_properties import step2_add_properties
from qac_gap.data.qac.step3_halide_cas import step3_query_halide_cas

# 每步独立运行，支持断点续传
step1_validate_cid("input.csv", "output_with_cid.csv")
cleaned = clean_qac_dataset("output_with_cid.csv")
step2_add_properties(cleaned, "output_with_cid_with_props.csv")
step3_query_halide_cas("output_with_cid_with_props.csv", "output_with_cid_with_cas.csv")
```

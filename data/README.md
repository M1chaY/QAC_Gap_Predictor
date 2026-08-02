# Data directory

项目版本：`Ver 5.0.1`。

本目录保存正式数据输入、可复现的数据处理产物和固定评估清单。模型训练、
预测、日志及图表不放在这里；它们分别位于 `models/` 和 `outputs/`。

## 子目录

| 目录 | 用途 | 是否属于正式发布数据 |
| --- | --- | --- |
| `manifests/` | 保存不可变的数据划分和身份清单 | 是 |
| `qac/` | 保存 QAC 候选生成、PubChem 验证、属性查询和 DFT 金标准输入 | 是 |
| `qm9/` | 保存 PyTorch Geometric 下载的 QM9 原始数据与本地处理缓存 | 否；属于可重建缓存，仅 README 进入 Git |

每个子目录都有自己的 `README.md`，说明其内部文件、生成方式和保留策略。

## 本目录文件

| 文件 | 内容和用途 | 生成方式 |
| --- | --- | --- |
| `.gitkeep` | 历史目录占位文件；不包含数据 | Git 维护 |
| `qac.csv` | 124 个通过身份匹配且具有有限 DFT `gap` 的 QAC；列为 `SMILES,gap` | `python scripts/data/prepare_qac_labels.py` |
| `qac.csv.md5.json` | `qac.csv` 的 MD5、样本数、列和来源文件指纹 | 与 `qac.csv` 同步生成 |
| `qac_prepared.joblib` | 124 个 QAC 的模型可读图、元数据及全局描述符；正式微调输入 | 对 `qac.csv` 运行 `python scripts/data/prepare_graphs.py` |
| `qm9.csv` | 28,790 个通过身份、元素、立体化学、描述符及构象检查的 QM9 训练样本 | `python scripts/data/prepare_qm9.py` |
| `qm9.csv.md5.json` | `qm9.csv` 的 MD5 及完整清洗/构图 provenance | 与 QM9 主流程同步生成 |
| `qm9_rejected.csv` | 102,041 条被排除的 QM9 记录及逐条拒绝原因；用于审计，不用于训练 | `python scripts/data/prepare_qm9.py` |
| `qm9_curation_report.json` | QM9 各清洗阶段数量、拒绝原因、软件版本、构图成功/失败统计和输出路径 | `python scripts/data/prepare_qm9.py` |
| `qm9_prepared.joblib` | 28,790 个模型可读 QM9 图及 provenance；正式搜索和预训练输入 | `python scripts/data/prepare_qm9.py` |
| `qm9_prepared.joblib.md5.json` | `qm9_prepared.joblib` 的 MD5、生成策略和软件版本 | 与 QM9 主流程同步生成 |

`.md5.json` 是对应数据文件的完整性伴随记录，不是独立数据集。不要只移动
数据文件而遗留其伴随记录，也不要手工修改其中的哈希或统计值。

## 正式依赖关系

```text
data/qac/qac_gap.xlsx
  + data/qac/dataset_qac_c20_with_cid_cleaned.csv
  -> data/qac.csv
  -> data/qac_prepared.joblib
  + data/manifests/qac_fixed_test_24.csv
  -> QAC fine-tuning

data/qm9/raw/ + data/qm9/processed/
  -> data/qm9.csv + data/qm9_rejected.csv
  -> data/qm9_prepared.joblib
  -> QM9 search and pretraining
```

`configs/qac_finetune.json` 和 `configs/qm9_pretrain.json` 保存正式训练输入的
SHA-256。发布或训练前应确认实际文件与配置指纹一致。

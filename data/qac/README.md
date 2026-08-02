# QAC data

本目录保存 QAC 候选从结构枚举到 PubChem 验证、属性补充和 DFT 标签输入的
正式数据链。查询型 CSV 支持断点恢复；同名 `.md5.json` 保存完成状态、统计
信息和文件指纹。

## 文件

| 文件 | 内容和用途 | 来源 |
| --- | --- | --- |
| `dataset_qac_c20.csv` | 碳原子数不超过 20 的 6,063 个唯一 QAC 阳离子候选；列为索引、碳数和 SMILES | `scripts/data/prepare_qac.py` 的候选生成步骤 |
| `dataset_qac_c20.csv.md5.json` | 上述候选表的 MD5、碳数上限和总数 | 候选生成步骤 |
| `dataset_qac_c20_with_cid.csv` | 6,063 个候选的 PubChem CID 查询状态；保留成功、明确不存在及可恢复错误信息 | `prepare_qac.py` 的 CID 步骤 |
| `dataset_qac_c20_with_cid.csv.md5.json` | CID 查询完成度、状态计数和 MD5 | CID 步骤 |
| `dataset_qac_c20_with_cid_cleaned.csv` | 按 `pubchem_status == FOUND and cid > 0` 保留的 378 个有效候选；是标签匹配和预测候选的正式身份表 | `prepare_qac.py` 的 clean 步骤 |
| `dataset_qac_c20_with_cid_cleaned.csv.md5.json` | 清洗前后计数、拒绝计数、规则和 MD5 | clean 步骤 |
| `dataset_qac_c20_with_cid_with_props.csv` | 378 个有效候选的名称、分子式、分子量、复杂度、可旋转键数、重原子数和 XLogP | `prepare_qac.py` 的 property 步骤 |
| `dataset_qac_c20_with_cid_with_props.csv.md5.json` | 属性查询完成度、失败数和 MD5 | property 步骤 |
| `qac_gap.xlsx` | DFT 金标准源表；工作表 `r4n_gap` 包含结构、HOMO、LUMO 和 gap 等结果 | 外部计算输入，不由仓库脚本生成 |

## 数据链

```text
dataset_qac_c20.csv
  -> dataset_qac_c20_with_cid.csv
  -> dataset_qac_c20_with_cid_cleaned.csv
  -> dataset_qac_c20_with_cid_with_props.csv

dataset_qac_c20_with_cid_cleaned.csv + qac_gap.xlsx
  -> ../qac.csv
  -> ../qac_prepared.joblib
```

微调的候选身份、属性表和 DFT 源表均由 `configs/qac_finetune.json` 中的
SHA-256 锁定。查询中间表虽然不直接送入模型，但用于恢复查询和审计 378 个
正式候选的来源，不应当作临时测试数据删除。

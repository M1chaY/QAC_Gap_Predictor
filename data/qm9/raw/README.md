# QM9 raw download

本目录由 PyTorch Geometric 的 `QM9` 数据加载器下载或复用。除本 README
外，全部内容均为可重建本地缓存并被 Git 忽略。

## 当前会生成或下载的文件

| 文件 | 内容和用途 |
| --- | --- |
| `gdb9.sdf` | QM9 分子三维结构和原子信息的 SDF 主文件 |
| `gdb9.sdf.csv` | 与 SDF 分子顺序对应的量化化学属性表，包括 HOMO、LUMO 和 gap |
| `uncharacterized.txt` | QM9 发布方标记为未表征或需排除的分子索引 |
| `QM9_README` | 上游 QM9 数据包附带的原始说明文件 |

这些文件不是仓库发布资产。删除后可从仓库根目录运行
`python scripts/data/prepare_qm9.py` 重新下载；重新下载需要网络。

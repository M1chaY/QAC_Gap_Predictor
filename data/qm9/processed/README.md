# QM9 PyG processed cache

本目录由 PyTorch Geometric 根据 `../raw/` 构建，供后续加载 QM9 时快速复用。
除本 README 外，全部内容均为可重建本地缓存并被 Git 忽略。

## 当前会生成的文件

| 文件 | 内容和用途 |
| --- | --- |
| `data_v3.pt` | PyG 序列化后的 QM9 图数据缓存；不是本项目最终训练用的 `data/qm9_prepared.joblib` |
| `pre_filter.pt` | 记录 PyG 预过滤配置的缓存哨兵 |
| `pre_transform.pt` | 记录 PyG 预变换配置的缓存哨兵 |

这些文件可以删除，之后运行 `python scripts/data/prepare_qm9.py` 会从原始
下载文件重新构建。正式训练输入位于 `data/qm9_prepared.joblib`，不要将两者
混淆。

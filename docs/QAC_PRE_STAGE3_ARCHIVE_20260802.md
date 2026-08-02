# QAC Stage 3 前历史归档（2026-08-02）

> v4.0.1 状态：本文件仅记录 Stage3 前的归档边界。正式 Stage3 已完成；最终
> 流程、指标、候选预测及 Cl/Br CAS Top5 见
> `reports/QAC_TRANSFER_LEARNING_COMPLETE_OPERATIONS_20260802.md`。

## 目的与边界

GitHub 保留从 QM9 获取、清洗、构图和超参数搜索，到 QAC 枚举、PubChem/CAS 查询、
数据准备、正式预训练和 Stage 3 训练的完整可复现主链。唯一不提交的是 GB 级 QM9
原始下载目录（继续由 `.gitignore` 排除）。

Stage 1/2 用于诊断预训练负迁移、比较方案和确定唯一 Stage 3 协议；旧模型对比、
旁路审计和失败尝试也不属于正式主链。本次将这些派生代码和产物移至本地
`archive/qac_pre_stage3_20260802/`，该目录不会上传 GitHub。

## 保留的活动资产

- QM9 主链：获取/清洗/构图代码、Optuna 与正式预训练代码，以及当前可提交的
  `data/qm9.csv`、`qm9_prepared.joblib`、拒绝表、校验和和整理报告；
- QAC 主链：分子枚举、CID/属性/CAS 查询、数据准备代码，以及 `data/qac/` 中的
  各阶段 CSV、校验和、DFT Excel 和 `data/qac_prepared.joblib`；
- Stage 3 正式脚本：`scripts/models/qac_finetune_stage3_reinit_head.py`；
- Stage 3 工具与测试：`src/qac_gap/training/qac_stage3_utils.py`、对应测试；
- Stage 3 所需运行基础：`src/qac_gap/training/`、`src/qac_gap/inference/`，以及
  薄 CLI `scripts/models/`；
- 不可替代输入：`data/qac_prepared.joblib`、候选 CSV、`qac_gap.xlsx`、完整 PubChem
  属性表、`models/qm9_pretrained.pt` 和 `data/manifests/qac_fixed_test_24.csv`；
- 协议依据：`configs/qac_stage3_v1.json` 和
  `reports/QAC_STAGE3_HANDOFF_20260802.md`。

## 归档内容

- `history/`：此前 506 个已追踪的历史快照、重复旧数据、旧模型、日志和报告；
- `models/params/`：Stage 1 CV 各轮、Stage 2、归因/骨干 CV、旧固定 Test 结果和
  QAC 审计产物；正式 QM9 搜索与预训练资产不在此归档范围；
- `models/predictions/`：`qac_fixed24_multiseed` 与 `qac_stage2_selected`；
- `models/`：所有旧 `qac_finetuned_fixed24_*` 和 `qac_finetuned_stage2_*` checkpoint，
  以及旧 QM9 新旧模型比较/demo与运行日志；
- `scripts/models/` 与 `tests/`：只服务于 QAC Stage 1/2 搜索、归因、固定 Test 旧
  流程、重复种子尝试或旧 QM9 对比实验的脚本和测试。

归档完成后共715个文件、91,516,075字节；所有文件仍可从本机归档目录恢复。

## 变更边界

- 本次归档操作本身未重新生成主链数据、未修改 `qm9_pretrained.pt`，也未在归档时执行 Stage 3 训练或 Test 评估；后续 v4.0.1 正式运行已经完成；
- 固定 Test 清单保留在活动路径，因为 Stage 3 必须按分子身份解析同一 24 个分子；
- 历史文件仅移动到本地忽略归档，不删除；Git 提交记录的是活动代码、必要数据、
  文档与从仓库工作树移除的历史路径。

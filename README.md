# HyperUAV

先读 [AGENTS.md](AGENTS.md)，再按本次工作选择入口：

| 工作 | 进度与交接 |
|---|---|
| 主线训练、基线、消融和正式比较 | [新路线现状](hyperuav-new-route-status.md) |
| HH-MRL论文复现 | [复现现状](hhmrl-reproduction-status.md) |
| 已有实验的机制疑问与验证 | [机制检查现状](hyperuav-diagnostics-status.md) |
| 创新候选、方法差异与证据整理 | [创新点现状](hyperuav-ideas-status.md) |

主线当前方案只维护在[唯一需求文档](docs/superpowers/specs/2026-10-10-hyperuav-env-rebuild-requirements-draft.md)。[统一Excel](docs/superpowers/reports/experiments.xlsx)分表记录正式结果、机制检查摘要、问题清单、复现入口和创新候选；具体用法见表内“填写说明”。

代码、文档、项目skill和Excel在本地维护，训练及原始产物在服务器；执行入口和范围以对应现状及用户当前任务为准。目录与记录的使用方式见[文档导航](docs/README.md)，本文件不复制实验进度或另定研究方案。

已清理的旧路线说明和历史执行提示词按原路径保存在本地Git tag `pre-doc-cleanup-20261205`（`ff58de6`），工作区不再保留archive目录。无Git备份的旧工作簿副本和两个压缩包已移到 `D:\CodeFile\HyperUAV-local-backup\archive-untracked\`；[stationary提示词](docs/superpowers/plans/2026-11-18-stationary.md)保留在plans目录。原 `environment/`、`marl_models/`、`scripts/` 等旧代码仍按既定切换安排保留，不作为新路线默认入口。

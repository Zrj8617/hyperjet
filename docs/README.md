# 文档目录

本页只说明文件放在哪里，长期规则读[AGENTS](../AGENTS.md)，实际进展读所属线路的现状文档。

| 内容 | 位置 |
|---|---|
| 主线当前环境与算法要求 | [唯一需求](superpowers/specs/2026-10-10-hyperuav-env-rebuild-requirements-draft.md) |
| 当前执行提示词 | `superpowers/plans/`；计划存在不代表已授权或执行完成 |
| 新路线核查、结果分析与配图 | `superpowers/reports/`及其中的`assets/` |
| 统一结果与问题记录 | [experiments.xlsx](superpowers/reports/experiments.xlsx) |
| 各线维护流程 | [维护skill](superpowers/skills/hyperuav-maintenance/SKILL.md) |
| 创新候选的详细维护 | [创新点现状](../hyperuav-ideas-status.md) |
| Excel具体登记操作 | [登记skill](superpowers/skills/hyperuav-experiment-log/SKILL.md) |
| HH-MRL论文核对报告 | [独立报告目录](../reproductions/hhmrl/docs/reports/) |
| 已清理的旧路线文档与历史提示词 | 本地Git tag `pre-doc-cleanup-20261205`（`ff58de6`），按原路径读取，如 `git -c core.autocrlf=true show pre-doc-cleanup-20261205:docs/hyperuav_clean_mainline_design.md` |
| 无Git备份的旧工作簿与两个压缩包 | 仓库外 `D:\CodeFile\HyperUAV-local-backup\archive-untracked\`；stationary提示词另保留在 `superpowers/plans/2026-11-18-stationary.md` |

你可以直接告诉当前窗口“继续主线”“继续复现”或提出一个具体机制疑问，AI按当前任务主动维护对应记录；这不是后台定时任务。普通概念问答不逐条记入问题清单，未决想法不会自动启动实验。

Excel中，主线用“实验总表／结果明细”，已完成的小检查用“机制检查”，临时机制小点从想到到验证后回填用“问题清单”；“HH-MRL复现”目前先留独立入口；创新候选用“创新点”，详细解释放独立创新点文档。具体状态值和字段只维护在填写说明与登记skill中。

`reports/2026-09-06-stage1-eft-anchored-credit-probe-result.json`是旧脚本的实际读取依赖，暂留原位；它不是当前主线的新实验。归档并不代表旧实验结论已经重新核实或旧计划全部通过验收。

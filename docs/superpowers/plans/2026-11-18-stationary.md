# 静止用户 S2 执行计划

**目标：** 按用户已确认的方案，运行固定 follow、放置 Actor、γ=0.99，seed10/11/12 各400次更新。

**方案与范围：** 唯一需求文档 §0.4.16、§0.5.11 为依据。新增用户配置 `stationary`，默认 false；本实验用独立配置副本开启 true。每个训练 seed 的 UE 布局由 seed 和固定布局回合0确定，跨回合、跨采样进程一致；评估 seed1 使用自己的固定布局。热点和 UAV 初始位置仍按原回合随机流生成。到达、DAG 随机流不改。保持奖励、观测、学习率、GAE、PPO等其他参数。

## 执行步骤

- [x] 修改 `environment_v2/settings/user_config.py`：追加默认关闭的静止用户字段，旧配置副本仍可读取。
- [x] 修改 `environment_v2/simulator.py`、`environment_v2/entities/user.py`：静止模式固定 UE 布局并停止移动；默认模式的随机序列和行为不变。
- [x] 修改 `config/user.toml` 及唯一需求文档：写清字段和本次400次对照，不把默认场景改为静止用户。
- [x] 新增 `experiments_v2/checks/stationary.py`：在服务器验证跨时隙/跨回合/跨实例固定坐标、训练与评估布局不同、任务仍随机，默认模式与修改前轨迹和 DAG 原数逐项相同。
- [x] 服务器保留修改前环境代码供上述默认回归检查；只同步本任务代码。
- [x] 检查后进行2次更新的小规模 follow/placement 训练，验证采样、配置、梯度/损失有限、非法放置0，并确认旧模式检查仍通过。
- [x] 启动前记录两端版本与dirty、服务器资源、实际目录和命令；正式名称按启动日为 `s2-stationary_<月日>`，不覆盖旧结果。
- [x] 资源允许时三个 seed 并发，每个32 episodes、32 workers、PPO15轮×1 minibatch。使用一次性后台启动程序，错开配置写入，为每个seed保存配置副本；异常时保留日志，不自动调参或重试。
- [x] 配置、首批更新和后台进程稳定后返回PID、日志/metrics路径、启动时间和预计完成时间，更新现状，不等待训练结束。

## 验证重点

固定布局不依赖worker首次拿到的episode；任务到达/DAG内容不因固定布局而重复；同seed同episode可复现；评估不使用训练seed布局；热点/UAV初始化仍逐episode变化。新旧场景的评估任务集合不同，只评价各自完整场景，不做单模块因果归因。

本地为编辑源，服务器 `/data2/zrj2025/HyperUAV-zdq` 执行。检查产物在 `output/checks/stationary/`，正式训练在 `output/runs/<实验名>/`。不提交代码、不进入S3，结果图后续只生成PNG。

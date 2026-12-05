# HH-MRL 论文复现核对与开源模块对应

核对日期：2026-12-02。对象：Rong 等，*Heterogeneous Hypergraph Multi-Agent Learning for UAV Collaboration in Disaster Scenarios*，IEEE TNSE 13，8362–8378，DOI：10.1109/TNSE.2026.3680588。

本报告完成论文与候选代码的静态核对，保存本次核对证据。用户已定：以成熟开源模块为基础复现，不以当前 HyperUAV 代码为底座。该论文的进度、已定方向和未决项独立维护在仓库根目录 [hhmrl-reproduction-status.md](../../../../hhmrl-reproduction-status.md)，不更新原有 HyperUAV 现状文档。本次未安装依赖、连接服务器或启动实验，不能把本报告中的建议直接当作已定设置。

## 1. 结论

**BenchMARL 离散 MASAC 与 DeepHypergraph HGNN 可以继续作为底座，但都不能原样拼起来就称为论文复现。** 超图传播公式已找到对应实现；主要适配量在联合动作 critic、两路超图融合和专用数据采集环境。环境服务规则的缺失，比网络层数更影响能否复现绝对吞吐结果。

- ✅ 已确认：五种离散移动动作；UAV、地面节点两类节点；UAV–UAV、UAV–GN 两类超边；两路传播独立参数；算法1要求拼接后再过 MLP；回放、双 Q、温度调节和目标 Q 网络。
- ✅ 已确认：论文表II与正文给出了地图、部分无线参数、batch、学习率、γ、τ、buffer 等数值，见第3节。
- 🟡 论文信息不足：节点具体特征、感知半径、时隙长度、数据与服务分配方式、能量参数、温度目标及部分训练口径。
- ❌ 更正之前过强的说法：不能因 BenchMARL 支持离散 MASAC，就认为其默认 critic 与论文联合动作 Q 函数一致；也不能认定 HGNN 输出9维必然代表9种动作。

## 2. 核对来源与版本

### 2.1 论文

用户提供的本地文件：[论文 PDF](D:/桌面/Heterogeneous_Hypergraph_Multi-Agent_Learning_for_UAV_Collaboration_in_Disaster_Scenarios.pdf)。重点核对 §III–V，并实际渲染检查 PDF第7–11页（印刷页8368–8372）的图3、算法1、算法2及表II；文字抽取另检查了结果、消融和参数敏感性部分。页码在下文使用“PDF页 / 印刷页”标记。

没有把算法框仅有标题的抽取文本当成完整伪代码，也没有从图线读取未经核实的小数。

### 2.2 开源代码

| 标识 | 本轮实际读取的来源 | 版本与用途 |
|---|---|---|
| B1 | [BenchMARL `benchmarl/algorithms/masac.py`](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/algorithms/masac.py) | 发布1.5.2的 commit `65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1`；检查离散策略与 critic 路径 |
| B2 | [BenchMARL `benchmarl/algorithms/common.py`](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/algorithms/common.py) | 同一 commit；回放与目标更新接线 |
| B3 | [BenchMARL `benchmarl/experiment/experiment.py`](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/experiment/experiment.py) | 同一 commit；优化器、采样、训练与评估入口 |
| B4 | [BenchMARL `masac.yaml`](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/conf/algorithm/masac.yaml) | 同一 commit；用于识别上游默认值，不当作论文参数 |
| B5 | [BenchMARL `setup.py`](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/setup.py) | 同一 commit；声明 `torchrl>=0.10,<0.12` |
| T1 | [TorchRL `torchrl/objectives/sac.py`](https://github.com/pytorch/rl/blob/v0.11.0/torchrl/objectives/sac.py) | `v0.11.0`；检查 `DiscreteSACLoss` 的目标值、actor、温度损失 |
| T2 | [TorchRL `torchrl/objectives/utils.py`](https://github.com/pytorch/rl/blob/v0.11.0/torchrl/objectives/utils.py) | `v0.11.0`；检查 `SoftUpdate` 的系数含义 |
| D1 | [DeepHypergraph `hgnn_conv.py`](https://github.com/iMoonLab/DeepHypergraph/blob/v0.9.7/dhg/nn/convs/hypergraphs/hgnn_conv.py) | `v0.9.7` tag；检查 `HGNNConv` |
| D2 | [DeepHypergraph `hypergraph.py`](https://github.com/iMoonLab/DeepHypergraph/blob/v0.9.7/dhg/structure/hypergraphs/hypergraph.py) | `v0.9.7` tag；检查 `Hypergraph`、`L_HGNN` 与平滑 |
| D3 | [DeepHypergraph `structure/base.py`](https://github.com/iMoonLab/DeepHypergraph/blob/v0.9.7/dhg/structure/base.py) | `v0.9.7` tag；图结构存储参考 |

BenchMARL 的版本提交由发布提交页与固定提交源码交叉核对。DHG 本轮核对到版本 tag，尚未取得该 tag 的实际 checkout commit；实现前应记录。TorchRL 0.11.0 落在 BenchMARL 声明范围内，但本轮没有实际安装验证组合。上述版本是核对快照，不宣称是当前最新版本或论文作者使用的版本。

论文运行环境是 Python 3.8.20、PyTorch 1.13.0。现代候选库需要另定兼容环境；不能一边使用新框架，一边宣称完整还原了作者的软件环境。

## 3. 已明确的论文设置

### 3.1 物理环境与指标

| 项目 | 论文内容 | 位置与边界 |
|---|---|---|
| 任务 | UAV协作收集救援人员终端数据；某终端数据收完后不再服务 | §III-A、§V-A；不是DAG计算卸载 |
| 地图 | 3000 m × 3000 m | 表II，11 / 8372 |
| 地面节点 | 50个，随机分布 | 表II、§V-A；具体初始分布及移动过程未定 |
| UAV数量 | 表II写4–50；图4收敛比较为4、8、10架 | 表II、图4；40架6000回合用时是另一段计算成本描述 |
| 速度 | 5 m/s 或10 m/s | §V-A；两档对应哪些实验未明确 |
| 动作 | 前、后、左、右、悬停，共5种离散选择 | §IV-A，7 / 8368 |
| 发射功率 | UAV功率10 dBm，即0.01 W | 表II；方向按论文式（1）实现，不能擅自换成UE功率 |
| 噪声谱密度 | −170 dBm/Hz | 表II |
| 带宽 | 180 × 10³ Hz，即180 kHz | 表II；不是180 MHz |
| 载频 | 2.4 GHz | 表II |
| 数据量 | 200 GB | 表II；全系统总量、每个GN数据量或其他口径未明确，不能自行分配 |
| 速率 | 香农公式＋自由空间损耗＋LoS/NLoS混合 | 式（1）–（4） |
| 能耗 | 飞行功率×飞行时间，加悬停采集功率×采集时间 | 式（6）–（10）；缺物理参数取值与时间安排 |
| 服务约束 | 每个GN同一时刻最多由一架UAV服务 | 式（11）；并未给出冲突分配算法 |
| 公平性 | 对所有GN截至当前时刻的平均吞吐计算Jain指数 | 式（13）（14）；零采集时的处理未给出 |
| 团队奖励 | `β × J(平均吞吐) × 本步总采集量 / E(t)` | 式（17）；β未给值 |
| 回合长度 | 每回合最多50步 | §V-A；每步实际秒数未明确 |
| 结果指标 | 总采集量、公平性、每回合全体UAV总能耗、综合效率 | §V-B、式（31）；“Average Energy Consumption”正文定义的是全体总能耗，不能直接除以UAV数 |

GB、Gbit、bit在实现和绘图时必须明确转换，尤其不能把表II的GB直接写成图中的Gbits。式（31）的总能耗分母与式（17）的逐步分母也不能混算成同一指标。

### 3.2 超图和学习参数

| 项目 | 论文内容 | 来源 |
|---|---|---|
| 节点投影 | UAV、GN分别通过自己的线性层和ReLU映射到公共维度 | 式（18） |
| 两类超边 | 每架中心UAV与可见UAV组成一类；中心UAV与可见GN组成另一类 | §IV-C；9 / 8370的例子明确包括中心UAV |
| 传播 | 两路分别使用对称归一化HGNN，超边权重矩阵为单位阵 | 式（20）（21） |
| 融合 | 取中心UAV两路表示，拼接，再送入MLP | 算法1第6–8行；正文只说拼接，算法补充了MLP |
| 层数 | 两层HGNN，各层后用ReLU | §V-A |
| 尺寸 | 第一层权重[4,256]，第二层[256,9] | §V-A；与独立初始投影、两路拼接后的维度衔接未完整交代 |
| 初始化 | 权重及偏置用均匀分布，范围与输出维度有关 | §V-A；具体公式未写清 |
| 优化器 | Adam | §V-A |
| Actor / Critic学习率 | 0.001 / 0.01 | §V-A |
| 折扣γ | 0.98 | 表II、§V-A |
| mini-batch | 256 | 表II |
| Replay容量 | 300000 | §V-A；联合时隙还是逐agent样本的计数口径未明确 |
| 软更新τ | 0.005 | 表II；与伪代码更新方向冲突，见第5节 |
| 随机种子 | 表II原文“Random seeds”，数值10 | 没有种子列表，尚不能判断为固定seed=10还是10次独立训练 |
| 训练模型选择 | 后续实验使用训练4000回合的模型 | §V-B，12 / 8373；不能拿6000回合时间说明代替 |
| SAC机制 | 双Q、目标Q、经验回放、自动温度；Q目标包含策略熵 | 式（25）–（30）、算法2 |

## 4. 论文步骤与开源模块对应

表中的“可复用”表示源代码功能匹配，不表示本地或服务器运行通过。

| 论文步骤 | 上游位置 | 可复用部分 | 必须适配或自行实现 |
|---|---|---|---|
| 观测嵌入，式（18） | PyTorch线性层；D1的输入变换可作参照 | 线性映射、ReLU | 两种节点的具体特征、尺度、可见范围；不能把任意4个特征冒充作者设置 |
| 邻域建图，式（19） | D2 `Hypergraph` | 超图结构表示 | 按感知范围分别建两路；保留中心UAV，不加入任务节点或KaHyPar |
| UAV–UAV传播，式（20） | D1 `HGNNConv`；D2 `L_HGNN` | 对称归一化传播 | 单位边权、独立参数及论文激活设置 |
| UAV–GN传播，式（21） | 同上，另建一套参数 | 同一算子 | 在混合节点图中传播，取中心UAV的输出；不能只编码GN后当成UAV特征 |
| 两路融合，算法1第8行 | 项目专用薄模块 | PyTorch拼接和MLP | 明确逐层融合还是末层融合，以及输入输出尺寸 |
| 离散actor | B1 `_get_policy_for_loss` | `Categorical`策略封装 | HGNN模型接入；最终输出5个动作概率；局部观测隔离 |
| 联合动作critic，式（28）（30） | B1两个离散value构建方法 | 集中式输入与动作价值组织可作基础 | 默认分支不含其他动作；非默认分支对logits取argmax，须改为符合回放/更新语义的其他agent动作 |
| Actor损失，式（28） | T1 `DiscreteSACLoss.actor_loss` | 离散概率加权、熵项、Q最小值 | 先核对其他agent动作的条件来源；论文对双Q索引、agent索引混写，不照抄索引错误 |
| Q目标与损失，式（29）（30） | T1 `_compute_target`、`qvalue_loss` | 双目标Q、离散期望、MSE | 联合下一动作条件、终止语义、当前图与下一图一一对应 |
| 温度更新，式（25） | T1 `_alpha_loss` | 正值温度参数化与优化框架 | 论文写α损失，上游优化log α；目标熵、学习率、共享范围待定，不能默认数值等价 |
| Replay，算法2 | B2 `get_replay_buffer` | 随机采样和TensorDict存储 | 保存原始观测/拓扑及下一状态；不能只存旧编码器算出的embedding |
| 目标更新 | B2 `get_loss_and_updater`；T2 `SoftUpdate` | 目标参数管理 | 明确τ作用于在线参数还是旧目标参数，见第5节 |
| 训练与评估 | B3 `Experiment` | 采样、日志、checkpoint等框架能力 | Actor/Critic独立学习率；4000回合与50步计数；评估动作与统计口径 |
| 通信、服务、能耗、奖励 | 论文§III、式（17） | PyTorch/NumPy基础运算 | 专用环境，没有在上述框架里找到本论文环境的现成实现 |

### 4.1 HGNN如何复用

D1的归一化算子与论文式（20）（21）匹配。其默认包含bias和0.5 dropout，`is_last=True`还会跳过激活；这些都不能直接沿用为论文设置。建议先使用单位边权、关闭dropout和BN，明确配置bias，并保留两层ReLU；其中论文未定的选项须记录为复现假设。[D1源码](https://github.com/iMoonLab/DeepHypergraph/blob/v0.9.7/dhg/nn/convs/hypergraphs/hgnn_conv.py)

如果严格按式（20）（21）无偏置实现，可直接复用D2的平滑操作，在线性变换处显式关闭bias。图每步变化时要更新相应结构，不能沿用上一时隙缓存。[D2源码](https://github.com/iMoonLab/DeepHypergraph/blob/v0.9.7/dhg/structure/hypergraphs/hypergraph.py)

另有一个真实建图差异：两架中心UAV可能产生成员完全相同的超边，DHG提供相同超边合并规则；论文没有说明是否合并。实现时必须明确保留每个中心的一条边还是去重，并在小图上核对关联矩阵，不能由容器默认行为静默决定。[结构入口](https://github.com/iMoonLab/DeepHypergraph/blob/v0.9.7/dhg/structure/hypergraphs/hypergraph.py)

### 4.2 MASAC如何复用

B4默认 `coupled_discrete_values=True`。此时B1由全局状态/联合观测预测每个agent各动作的Q值，没有显式输入其他agent动作；与论文写出的 `Q_i(o,a_1,…,a_N)`不直接对应。[默认配置](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/conf/algorithm/masac.yaml)

改为False也没有自动解决：B1的 `_others_actions` 对传入logits取argmax，再构造其他agent的one-hot动作；不能把它当成回放中真实执行动作或下一策略随机动作。[两个critic分支及辅助函数](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/algorithms/masac.py)

因此建议保留BenchMARL/TorchRL训练基础，适配联合动作条件。当前Q拟合使用回放联合动作；下一目标使用下一观测的策略动作；actor更新时对自己的5个动作求期望，其他agent动作的采样/条件方式明确记录。论文没有写完整离散推导，这属于需要确认的实现解释，并非已证实的作者代码。[离散SAC损失](https://github.com/pytorch/rl/blob/v0.11.0/torchrl/objectives/sac.py)

只枚举自己5个动作，不枚举所有UAV的联合动作组合；4架已是5⁴种，10架是5¹⁰种（按五动作自算）。图编码器须在训练中重算，actor、双critic和目标critic的参数归属要清楚，避免冻结旧embedding或重复优化同一编码器参数。

B3默认给各损失优化器使用同一个 `config.lr`，不能同时实现论文Actor=0.001与Critic=0.01；需在优化器建立处做小范围适配。温度学习率不借此猜填。[优化器来源](https://github.com/facebookresearch/BenchMARL/blob/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1/benchmarl/experiment/experiment.py)

## 5. 缺失、冲突和建议处理

### 5.1 两个需要纠正理解的点

**五动作与九维：不是已证明的动作数冲突。** §IV-A明确5个动作；§V-A明确HGNN第二层9维。但HGNN输出可以是latent特征，再由actor映射到5个logits。算法1的融合MLP也支持这种可能。建议以5动作作为已明确设置，把9维保留为图表示候选；完整的“原始特征→初始投影→两层传播→融合→动作头”尺寸必须另画清楚。不能把9维改成5维后仍宣称完整照论文，也不能擅自加斜向动作。

**软更新存在真正的系数冲突。** 算法2第15行显示 `target ← τ×target + (1−τ)×online`，表IIτ=0.005，对应在线权重0.995；§V-D却说τ很小时目标网络滞后，更符合在线权重为τ的常见写法。正文还把该操作误指到算法第13行，并提到actor目标复制，而算法初始化只有两个目标Q。建议采用“在线权重0.005”的慢更新解释，明确标为针对论文内部冲突的解释，不能悄悄修正。[TorchRL系数定义](https://github.com/pytorch/rl/blob/v0.11.0/torchrl/objectives/utils.py)

### 5.2 环境关键缺口

| 缺口 | 为什么影响结果 | 下一步需要确定的内容 |
|---|---|---|
| 感知半径、UAV高度、初始位置 | 决定谁能看到谁、建哪些超边、多少GN能传输 | 数值、2D/3D距离判据、起始部署方式 |
| GN移动 | 论文强调动态位置，算法2又只明确每回合重置 | 回合内是否移动、速度与边界规则；不能把静止或随机游走任一个当作原设定 |
| 每步Δt与移动/采集时序 | 决定单步位移、采集bit数和能耗 | 每步秒数，先飞还是先采集，悬停采集占多久 |
| 服务矩阵S的产生 | 动作只有飞行，论文却需要分配GN给UAV | 多机覆盖冲突如何解决，一架UAV能同时服务几个GN，带宽如何分配 |
| 200 GB的含义 | 决定可收集总量及任务是否能完成 | 总量还是每节点量，分布、单位、数据是否随时间补充 |
| 能量、存储、边界 | 式（16）有电池和存储约束，缺数值及耗尽行为 | 旋翼功率各常数、预算、容量、越界处理、回合终止条件 |
| 物理层具体参数 | 式（2）–（4）需要LoS/NLoS系数 | a、b、LoS/NLoS增益；不额外发明同频干扰机制 |
| 奖励与指标口径 | β、零吞吐的Jain指数、E(t)/E会影响训练及比较 | β取值、初始公平性约定、每步能耗与总能耗、式（31）计算方法 |

论文式（11）只限制每个GN最多一架服务，无法推出“最近UAV服务”“最强链路服务”或“按编号抢占”；任意采用其中一种都要标为自定规则。现有证据不足以承诺复现论文数百Gbits的绝对值，也不据此认定论文数字错误。

### 5.3 网络和训练缺口

| 缺口 | 已有证据 | 建议与边界 |
|---|---|---|
| 节点字段及维度 | §IV只写状态；§V给出[4,256] | 先列出字段及单位，不从4维反推唯一特征定义 |
| 两层与两路的衔接 | 两路独立传播、拼接MLP；两层尺寸另述 | 分清每路两层还是融合后再传播；列为结构假设 |
| actor/critic可见信息 | actor局部；Q公式有联合观测与动作 | 保留actor局部限制；critic全局信息作为公式支持的解释，图3不足以确定具体读出与共享 |
| 温度调节 | 式（25）使用α；说明按agent调节；未给H₀及温度学习率 | 不直接套B4目标熵0.2倍log(动作数)或单group共享α当成作者设置 |
| 参数共享、编码器共享 | 未明确 | 明确逐agent/共享actor及各Q独立编码器，再确认优化器归属 |
| 学习开始阈值与更新频次 | 正文写Thres_size，算法2未完整给出采集—更新关系 | 明确warmup步数、每环境步更新次数，不沿用PPO轮数 |
| terminal与50步截断 | 论文Q目标不带done，正文最多50步 | 区分任务完成和时间上限；明确是否自举，不凭框架默认决定 |
| 训练及评估规模 | 4000回合模型、40架6000回合用时、表II种子10 | 分别记录；评估回合数、种子列表与随机/argmax执行尚缺 |
| 基线及消融 | 六种比较方法；w/o GL、w/o HGL | RND可先实现；LOSA和各学习基线细节仍需对应原文/原代码，不用简单贪心冒充LOSA |

温度目标的B4默认来源是上游而非论文。TorchRL使用log α损失与概率加权，和纸面α损失目标相关，但优化轨迹不能因此视为逐步等价。[温度实现](https://github.com/pytorch/rl/blob/v0.11.0/torchrl/objectives/sac.py)

## 6. 下一步与验收

本轮核对已完成；上面的缺口是明确的证据边界，不是要求补一整套泛化框架。下一个工作单元应先形成**少量关键复现假设的选择稿**，优先解决服务分配、Δt/数据口径、感知与运动、网络尺寸和联合动作critic。可追溯到论文参考文献的设置再查上游，仍缺的给出具体可执行选择，由用户确定，不能通过训练效果反向猜作者设置。

复现项目根目录已定为同仓库 `reproductions/hhmrl/`，本报告放在该项目的 `docs/reports/`。研究设置确定后，再写执行提示词并确定内部代码模块，进度与已确认选择记录到仓库根目录 `hhmrl-reproduction-status.md`。原有MAPPO+DAG需求不直接套用于这篇MASAC数据采集论文，也不将独立复现方案写入原有DAG路线的现状文档。

后续检查只围绕真实差异，在服务器执行：

1. **环境：** 单GN采集量与“速率×采集时间”一致；剩余数据逐步扣减；两机覆盖同一GN不重复采集；采集总量不超过初始数据；飞行与采集能耗分别核对式（6）–（10）。
2. **超图：** 手工小图的两路传播与式（20）（21）矩阵乘法一致；中心节点、自包含、重复超边策略与度数正确；改变局部不可见GN时，该actor输入不变。
3. **学习：** 两个agent、每个5动作的固定样本上，对当前Q取值、下一目标、actor期望和温度更新方向作数值核对；检查其他agent动作确实来自所选阶段的正确来源。
4. **工程：** 分别确认两类学习率、在线/目标参数软更新权重、训练时编码器重算；先跑一个完整回合和一次更新，再小规模训练。
5. **正式比较：** 按论文4000回合节点评估；统一场景及指标，独立种子统计；先RND及w/o GL，再完整HH-MRL和其余基线。最终报告分清规则自洽、相对趋势和绝对数值三层证据。

本次没有运行上述检查，不把静态公式匹配写成数值等价；没有新增实验结果，因此不登记Excel。`search-first`、`reproduce`等skill仍未安装，上游源码也未作为依赖落入项目；本轮复用的是其检索思路，交付物为本报告。

"""从时隙快照构造局部观测、候选特征和集中式状态。"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from environment_v2.communication.routing import Hop, LinkType
from environment_v2.types import TaskStatus


TASK_CYCLES = 1.5e8
BITS = 1e6
GRID_SIDE = 4
TASK_COMMON_DIM = 8
USER_INFO_DROP_COLUMNS = {
    "full": (),
    "quadrant": (23, 24),
    "count": (23, 24, 25, 26, 27, 28),
}


def get_feature_scales(settings):# 定义归一化尺度 （分母）
    """集中定义固定缩放，不使用运行时统计量。"""
    return SimpleNamespace(
        users=settings.user.count,
        dags=settings.user.count,
        tasks=settings.user.count * settings.dag.max_tasks,# 一个时隙内所有新 DAG 的最大子任务数量估计值
        dag_tasks=settings.dag.max_tasks,
        frequency=settings.uav.cpu_frequency_hz,
        task_cycles=TASK_CYCLES,
        bits=BITS,
        duration=settings.scheduling.deadline_s,
        deadline=settings.scheduling.max_deadline_s,
        parents=settings.dag.max_parents,
        children=settings.dag.max_tasks - 1,
        level=settings.dag.max_levels - 1,
        position=settings.region.side_length_m,
        associated_position=415.,  # 两种相对质心共用的固定距离尺度（m）
        dag_cycles=settings.user.cpu_frequency_hz * settings.scheduling.deadline_s,
        uav_cycles=settings.uav.cpu_frequency_hz * settings.scheduling.slot_duration_s,
        global_cycles=settings.uav.count * settings.uav.cpu_frequency_hz * settings.scheduling.slot_duration_s,
    )


@dataclass
class Features:
    """一个时隙的定长观测及紧凑子任务列表。"""

    observations: np.ndarray
    state: np.ndarray
    task_features: np.ndarray
    available_actions: np.ndarray
    owners: np.ndarray
    keys: list
    ranks: dict
    weights: np.ndarray


def summarize_work(snapshot, settings, decisions):
    """按设备统计未完成工作，按源用户统计计算需求和最终交付缺口。"""
    n, m = settings.uav.count, settings.user.count
    deadlines = np.full(n + m, np.inf)
    waiting = np.zeros((n + m, 2))
    returns = np.zeros(n + m)
    cycles = np.zeros(m)
    active = np.zeros(m)
    earliest = np.full(m, np.inf)
    for dag in snapshot.new_dags:
        cycles[dag.ue_id] += dag.cpu_cycles.sum()
    for dag in snapshot.old_dags:
        ue = dag.ue_id
        active[ue] += 1
        left = dag.deadline_time_s - snapshot.slot * settings.scheduling.slot_duration_s
        earliest[ue] = min(earliest[ue], left)
        children = {j for _, j in dag.edges}
        for i in decisions.get(dag.id, ()):
            cycles[ue] += snapshot.tasks[dag.id, i].remaining_cycles
        for i in range(dag.num_tasks):
            task = snapshot.tasks[dag.id, i]
            device = n + ue if task.device is None else task.device
            if task.status != TaskStatus.FINISHED:
                deadlines[device] = min(deadlines[device], left)
            if task.status == TaskStatus.WAITING_DATA and i in children:
                frequency = settings.user.cpu_frequency_hz if task.device is None else settings.uav.cpu_frequency_hz
                waiting[device] += (1, task.remaining_cycles / frequency)
            result = snapshot.data.get((dag.id, "return", i))
            if result and None in result.paths:
                path = result.paths[None]
                # 出口按当前负责发送的设备归属，空空中继进度不抵扣最终收件量。
                source = path[0][0].sender if path else task.device
                missing = next((bits for hop, bits in path if hop.link_type == LinkType.AIR_TO_GROUND),
                               dag.output_bits[i])
                returns[source] += missing
                returns[n + ue] += missing
        for purpose in ("input", "predecessor", "return"):
            for i in range(dag.num_tasks):
                data = snapshot.data.get((dag.id, purpose, i))
                if data:
                    for path in data.paths.values():
                        if path:
                            kind, sender = path[0][0].sender_key
                            device = n + ue if kind == "ue" else sender
                        else:
                            source = data.holders[0]
                            device = n + ue if source is None else source
                        deadlines[device] = min(deadlines[device], left)
    deadlines[np.isinf(deadlines)] = 0
    return deadlines, waiting, returns, cycles, active, earliest


def input_status(ers, snapshot, dag, parents, node, target):
    """已知断路优先，尚未产生的前驱结果记未知。"""
    if not parents:
        if (dag.id, node) in snapshot.tasks:
            seconds = ers.data_duration(snapshot, dag, "input", node, target)
        else:
            seconds = ers.upload_duration(snapshot, dag.ue_id, target, dag.input_bits[node])
        return int(np.isfinite(seconds)), seconds if np.isfinite(seconds) else 0.
    status = 1
    for parent in parents:
        if (dag.id, "predecessor", parent) not in snapshot.data:
            status = -1
        elif not np.isfinite(ers.data_duration(snapshot, dag, "predecessor", parent, target)):
            return 0, 0.
    return status, 0.


class FeatureBuilder:
    """共享特征定义，训练和评估使用同一入口。"""

    def __init__(self, settings, ers, user_info):
        self.settings, self.ers = settings, ers
        self.scales = get_feature_scales(settings)
        # 下面这三个都没懂
        full_observation_dim = 2 + (settings.uav.count - 1) * 5 + 7 + 3
        full_observation_dim += 2 * settings.uav.count + settings.uav.count + 12
        self.observation_dim = full_observation_dim - len(USER_INFO_DROP_COLUMNS[user_info])
        self.state_dim = settings.uav.count * full_observation_dim + 3 + GRID_SIDE ** 2 + 1 + 2
        self.task_dim = TASK_COMMON_DIM + 5 + 14
        self.drop_columns = USER_INFO_DROP_COLUMNS[user_info]

    def build(self, snapshot):
        """候选和邻居负载均来自本时隙快照，不含分配后的信息。"""
        scales, count = self.scales, self.settings.uav.count # 统计每架 UAV 的任务负载
        loads = np.zeros((count, 3)) # 记录管理的DAG数量，子任务数量，DAG总计算量
        for dag in snapshot.new_dags: # 遍历本时隙新生成的DAG
            if dag.id in snapshot.candidates: # 是否在候选集合中
                owner = snapshot.manager_uav[dag.ue_id] # 获取产生这个DAG的UE所对应的管理UAV
                loads[owner] += (1, dag.num_tasks, dag.cpu_cycles.sum()) # 这里统计的是 DAG 的管理归属负载，不是说这些任务最终全部在这架 UAV 上执行

        # 负载归一化
        scaled_loads = loads / (scales.dags, scales.tasks, scales.uav_cycles)
        uav_backlogs = np.column_stack((snapshot.uav_cpu_backlog_s,
                                        snapshot.uav_tx_backlog_bits / scales.bits))
        ue_backlogs = np.column_stack((snapshot.ue_cpu_backlog_s,
                                       snapshot.ue_tx_backlog_bits / scales.bits))
        decisions = snapshot.decisions
        deadlines, waiting, returns, cycles, active, earliest = summarize_work(snapshot, self.settings, decisions)
        waiting[:, 0] /= scales.tasks
        weights = np.zeros((scales.users, 3))
        weights[:, 0] = cycles / scales.frequency
        # 构建观测
        observations = []
        for owner in range(count):
            position = snapshot.uav_positions[owner, :2] # 获取位置 取前两个坐标
            values = list(position / scales.position)
            backlogs = list(uav_backlogs[owner])
            limits = [deadlines[owner]]
            for neighbor in range(count): #获取邻居信息
                if neighbor == owner:
                    continue
                if snapshot.uav_adjacency[owner, neighbor]:
                    relative = (snapshot.uav_positions[neighbor, :2] - position) / scales.position # 计算相对位置
                    values.extend((1, *relative, *scaled_loads[neighbor, 1:])) # 添加邻居的五个特征：是否相连，相对x，相对y，邻居任务数量负载，邻居计算量负载
                    backlogs.extend(uav_backlogs[neighbor])
                    limits.append(deadlines[neighbor])
                else:
                    values.extend((0, 0, 0, 0, 0))
                    backlogs.extend((0, 0))
                    limits.append(0.)
            # 获取当前UAV管理的UE
            associated = (snapshot.manager_uav == owner) & snapshot.coverage[:, owner] # 筛选出了真正由当前 UAV 管理并且位于覆盖范围内的 UE
            relative = snapshot.ue_positions[associated, :2] - position
            centroid = relative.mean(axis=0) if len(relative) else np.zeros(2) # 计算相对位置质心，所有UE相对坐标的平均值
            # 以每架uav为中心 统计UE的分布 四象限统计
            quadrants = np.bincount((relative[:, 0] >= 0).astype(int) * 2
                                   + (relative[:, 1] >= 0).astype(int), minlength=4)
            proportions = quadrants / len(relative) if len(relative) else np.zeros(4)
            # 该UAV的所有局部信息加入观测：ue数量，ue质心位置，ue四象限分布，当前uav自身管理负载
            values.extend((len(relative) / scales.users, *(centroid / scales.associated_position),
                           *proportions, *scaled_loads[owner], *backlogs))
            for ue in np.flatnonzero(associated):
                for col, hop, bits in (
                    (1, Hop(ue, owner, LinkType.GROUND_TO_AIR), snapshot.ue_tx_backlog_bits[ue]),
                    (2, Hop(owner, ue, LinkType.AIR_TO_GROUND), returns[count + ue]),
                ):
                    if bits:
                        weights[ue, col] = self.ers.router.transfer_duration_s(
                            hop, bits, snapshot.ue_positions, snapshot.uav_positions)
            demand = weights[associated].sum(axis=1)
            weighted = np.average(relative, axis=0, weights=demand) if demand.sum() else np.zeros(2)
            limit = earliest[associated].min(initial=np.inf)
            values.extend((*limits, limit if np.isfinite(limit) else 0.,
                           *waiting[owner], *waiting[count:][associated].sum(axis=0),
                           returns[owner] / scales.bits, returns[count:][associated].sum() / scales.bits,
                           active[associated].sum() / scales.users, *ue_backlogs[associated].sum(axis=0),
                           *(weighted / scales.associated_position)))
            observations.append(values)
        full_observations = np.asarray(observations, dtype=np.float32)
        # 构建ue空间分布
        grid, _, _ = np.histogram2d(
            snapshot.ue_positions[:, 0], snapshot.ue_positions[:, 1],
         
           bins=GRID_SIDE, range=((0, scales.position), (0, scales.position)),
        )
        # 构建集中式全局状态 state
        state = np.concatenate((full_observations.ravel(), ( # 拼接所有uav的局部观测
            len(snapshot.new_dags) / scales.dags, # 统计当前时隙新产生的 DAG 数量，并归一化
            sum(d.id not in snapshot.candidates for d in snapshot.new_dags) / scales.dags, # 非候选
            sum(dag.cpu_cycles.sum() for dag in snapshot.new_dags) / scales.global_cycles, # 当前时隙所产生的所有DAG的总计算量/理论上所有UAV的计算能力
        ), grid.ravel() / scales.users, ( # 全局ue空间分布
            (self.settings.scheduling.episode_slots - snapshot.slot)
            / self.settings.scheduling.episode_slots,
            len(snapshot.old_dags) / scales.dags, sum(map(len, decisions.values())) / scales.tasks,
        ))).astype(np.float32)
        # 计算ERS任务优先级
        ranks = self.ers.rank_tasks(snapshot)
        # 初始化子任务特征容器
        keys, owners, task_features, masks = [], [], [], [] # 子任务标识，所属UAV，子任务在各个候选执行节点上的特征，子任务允许选择的执行节点
        for dag in (*snapshot.new_dags, *snapshot.old_dags):
            if dag.id not in decisions:
                continue
            owner = int(snapshot.manager_uav[dag.ue_id])
            # 识别DAG的出入口
            parents = [[] for _ in range(dag.num_tasks)]
            degrees = [0] * dag.num_tasks
            for i, j in dag.edges:
                parents[j].append(i)
                degrees[i] += 1
            for task in decisions[dag.id]:
                key = dag.id, task
                original = snapshot.tasks.get(key)
                # 子任务不是入口或者出口节点
                entry, sink = not parents[task], not degrees[task]
                # 初始化候选节点的特征矩阵
                candidates = np.zeros((count + 1, self.task_dim), dtype=np.float32)
                mask = np.zeros(count + 1, dtype=bool)
                # 构建子任务的公共特征 均已归一化
                common = (
                    dag.cpu_cycles[task] / scales.task_cycles, dag.output_bits[task] / scales.bits,
                    float(entry), float(sink), ranks[key] / scales.duration if np.isfinite(ranks[key]) else 0.,
                    dag.input_bits[task] / scales.bits if entry else 0,
                    dag.cpu_cycles.sum() / scales.dag_cycles, dag.num_tasks / scales.dag_tasks,
                    len(parents[task]) / scales.parents, degrees[task] / scales.children,
                    dag.levels[task] / scales.level, dag.deadline_duration_s / scales.deadline,
                    max(0., dag.deadline_time_s - snapshot.slot * self.settings.scheduling.slot_duration_s)
                    / scales.deadline,
                ) # 子任务计算量，子任务输出数据量，是否入口，是否出口，ERS排序值，子任务输入数据量 /（如果是入口），DAG总计算量，DAG总子任务数
                
                # 遍历子任务的候选执行节点
                for node in snapshot.choices(key):
                    slot = 0 if node is None else node + 1
                    frequency = (self.settings.user.cpu_frequency_hz if node is None
                                 else self.settings.uav.cpu_frequency_hz)
                    visible = node in snapshot.candidates[dag.id]
                    load = (0, 0) if node is None or not visible else scaled_loads[node, 1:]
                    local = node is None
                    device = count + dag.ue_id if local else node
                    backlog = (0., 0.)
                    if visible:
                        backlog = ue_backlogs[dag.ue_id] if local else uav_backlogs[node]
                    reachable, upload, back = -1, 0., 0.
                    if visible:
                        reachable, upload = input_status(self.ers, snapshot, dag, parents[task], task, node)
                        if sink:
                            back = self.ers.return_duration(snapshot, dag.ue_id, node, dag.output_bits[task])
                    candidates[slot] = (*common, float(local), float(node == owner),
                        frequency / scales.frequency, *load,
                        self.ers.compute_duration(dag.cpu_cycles[task], node) / scales.duration, # 预计时间都是ers来算
                        upload / scales.duration, back / scales.duration if np.isfinite(back) else 0.,
                        *backlog, deadlines[device] if visible else 0.,
                        original is not None and original.device == node, visible, reachable)
                    mask[slot] = True
                keys.append((dag.id, task)) # 保存子任务信息
                owners.append(owner) # 保存子任务所属UAV
                task_features.append(candidates) # 保存子任务在各个候选执行节点上的特征
                masks.append(mask)
        observations = np.delete(full_observations, self.drop_columns, axis=1)
        return Features(observations, state,
                        np.asarray(task_features, dtype=np.float32).reshape(-1, count + 1, self.task_dim),
                        np.asarray(masks, dtype=bool).reshape(-1, count + 1),
                        np.asarray(owners, dtype=np.int64), keys, ranks, weights)

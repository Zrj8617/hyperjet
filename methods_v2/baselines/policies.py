"""基于新旧待决策节点的规则分配，以及使用独立随机流的随机飞行。"""

from itertools import permutations

import numpy as np

from environment_v2.communication.routing import Router
from environment_v2.contracts import FlightActions, Placements, Snapshot
from environment_v2.entities.region import Region
from environment_v2.entities.uav import limit_flight
from environment_v2.settings import Settings
from environment_v2.types import TaskStatus
from methods_v2.ers import ERS, sort_placements


def choose_random(snapshot: Snapshot, ers: ERS, rng: np.random.Generator) -> Placements:
    """每个子任务在其候选元组中均匀选节点，再按 ERS 排序。"""
    ranks = ers.rank_tasks(snapshot)
    placements = []
    for key in sorted(ranks):
        candidates = snapshot.choices(key)
        placements.append((key, candidates[int(rng.integers(len(candidates)))]))
    return sort_placements(placements, ranks)


def choose_local(snapshot: Snapshot, ers: ERS) -> Placements:
    """将全部待决策子任务放在各自 UE，再按 ERS 排序。"""
    ranks = ers.rank_tasks(snapshot)
    return sort_placements([(key, None) for key in ranks], ranks)


def _estimate_ready(ers, snapshot, dag, node, target, parents, finishes, assignments):
    """保留原始依赖，分别估计已完成、运行中和本轮安排的前驱。"""
    if not parents:
        if (dag.id, node) in snapshot.tasks:
            return ers.data_duration(snapshot, dag, "input", node, target)
        return ers.upload_duration(snapshot, dag.ue_id, target, float(dag.input_bits[node]))
    ready = 0.
    for parent in parents:
        key = (dag.id, parent)
        task = snapshot.tasks.get(key)
        if task and task.status == TaskStatus.FINISHED:
            arrival = ers.data_duration(snapshot, dag, "predecessor", parent, target)
        else:
            if task and task.status == TaskStatus.RUNNING:
                finish, source = task.remaining_s, task.device
            else:
                finish, source = finishes[key], assignments[key]
            arrival = finish + ers.predecessor_duration(
                snapshot, dag.ue_id, source, target, float(dag.output_bits[parent]))
        ready = max(ready, arrival)
    return ready


def _available(snapshot, ers):
    """只扣除本轮重新安排的排队负载，运行中和无覆盖的积压照留。"""
    uav, ue = snapshot.uav_cpu_backlog_s.copy(), snapshot.ue_cpu_backlog_s.copy()
    for dag in snapshot.old_dags:
        if dag.id not in snapshot.candidates:
            continue
        for node in range(dag.num_tasks):
            task = snapshot.tasks[dag.id, node]
            if task.status == TaskStatus.QUEUED_COMPUTE:
                load, index = (ue, dag.ue_id) if task.device is None else (uav, task.device)
                load[index] = max(0., load[index] - ers.compute_duration(dag.cpu_cycles[node], task.device))
    return uav, ue


def choose_greedy(snapshot: Snapshot, ers: ERS) -> Placements:
    """按最大 rank 逐个 DAG 为剩余节点选择同一设备。"""
    ranks = ers.rank_tasks(snapshot)
    decisions = snapshot.decisions
    dags = sorted(
        (d for d in (*snapshot.new_dags, *snapshot.old_dags) if d.id in decisions),
        key=lambda d: (-max(ranks[d.id, i] for i in decisions[d.id]), d.id),
    )
    uav, ue = _available(snapshot, ers)
    placements = []
    for dag in dags:
        nodes = decisions[dag.id]
        inputs = {i: [] for i in nodes}
        sinks = set(nodes)
        for parent, child in dag.edges:
            sinks.discard(parent)
            if child in inputs and parent not in inputs:
                inputs[child].append(parent)
        children = {child for _, child in dag.edges}
        entries = [i for i in nodes if inputs[i] or i not in children]
        cycles = sum(dag.cpu_cycles[i] for i in nodes)

        def estimate(device):
            data = max(_estimate_ready(ers, snapshot, dag, i, device, inputs[i], {}, {}) for i in entries)
            load = ue[dag.ue_id] if device is None else uav[device]
            back = max(ers.return_duration(snapshot, dag.ue_id, device, dag.output_bits[i]) for i in sinks)
            return max(data, load) + ers.compute_duration(cycles, device) + back

        choices = [device for device in snapshot.choices((dag.id, nodes[0]))
                   if all(device in snapshot.choices((dag.id, i)) for i in nodes)]
        selected = min(choices, key=estimate)
        load, index = (ue, dag.ue_id) if selected is None else (uav, selected)
        load[index] += ers.compute_duration(cycles, selected)
        placements.extend(((dag.id, i), selected) for i in nodes)
    return sort_placements(placements, ranks)


def choose_fixed(snapshot: Snapshot, ers: ERS) -> Placements:
    """按节点编号固定选本地、管理 UAV 或邻居，再用现有 ERS 排序。"""
    assignments = []
    for dag_id, nodes in snapshot.decisions.items():
        candidates = snapshot.candidates[dag_id]
        for node in nodes:
            execution = None if node % 4 == 3 else candidates[1 + node % (len(candidates) - 1)]
            assignments.append(((dag_id, node), execution))
    if not assignments:
        return assignments
    return sort_placements(assignments, ers.rank_tasks(snapshot))


def choose_heft(snapshot: Snapshot, ers: ERS) -> Placements:
    """按 ERS 逐个子任务选择预计完成最早的候选，并更新节点空闲时刻。"""
    return choose_backlog(snapshot, ers)


def choose_backlog(snapshot: Snapshot, ers: ERS, *, scope="C", trials=None) -> Placements:
    """用步首剩余工作时间初始化所有管理机共享的全局 HEFT 式估时表。"""
    available = _available(snapshot, ers)
    tables = [available] * len(snapshot.uav_positions)
    return _choose_heft(snapshot, ers, tables, scope, trials)


def choose_heft_uav(snapshot: Snapshot, ers: ERS) -> Placements:
    """各管理 UAV 独立记账，用邻居管理负载初始化其空闲时刻。"""
    count = len(snapshot.uav_positions)
    loads = np.zeros(count)
    decisions = snapshot.decisions
    for dag in (*snapshot.new_dags, *snapshot.old_dags):
        if dag.id in decisions:
            loads[snapshot.manager_uav[dag.ue_id]] += sum(dag.cpu_cycles[i] for i in decisions[dag.id])
    available = loads / ers.settings.uav.cpu_frequency_hz
    tables = []
    for owner in range(count):
        uav_available = available.copy()
        uav_available[owner] = 0.0
        tables.append((uav_available, np.zeros(len(snapshot.ue_positions))))
    return _choose_heft(snapshot, ers, tables)


def _choose_heft(snapshot: Snapshot, ers: ERS, tables, scope="C", trials=None) -> Placements:
    """共用 ERS 决策循环，按 DAG 管理者选取节点空闲时刻表。"""
    ranks = ers.rank_tasks(snapshot)
    order = sort_placements([(key, None) for key in ranks], ranks)
    dags = {dag.id: dag for dag in (*snapshot.new_dags, *snapshot.old_dags) if dag.id in snapshot.candidates}
    predecessors = {key: [] for key in ranks}
    parents = set()
    for dag in dags.values():
        for parent, child in dag.edges:
            if (dag.id, child) in predecessors:
                predecessors[dag.id, child].append(parent)
            parents.add((dag.id, parent))

    def place(key, candidates, table, finishes, assignments):
        """试排和正式分配共用估时，只更新传入的表。"""
        dag_id, task = key
        dag = dags[dag_id]
        uav_available, ue_available = table
        estimates = []
        for node in candidates:
            ready = _estimate_ready(ers, snapshot, dag, task, node, predecessors[key], finishes, assignments)
            available = ue_available[dag.ue_id] if node is None else uav_available[node]
            finish = max(ready, available) + ers.compute_duration(float(dag.cpu_cycles[task]), node)
            score = finish  # 回传只用于选节点，不占 CPU
            if key not in parents:
                score += ers.return_duration(snapshot, dag.ue_id, node, float(dag.output_bits[task]))
            estimates.append((node, finish, score))
        selected, finish, score = min(estimates, key=lambda item: item[2])
        assignments[key], finishes[key] = selected, finish
        # 输入无路只阻塞后继，回传无路仍计入已安排的计算。
        if not np.isfinite(finish):
            return score
        if selected is None:
            ue_available[dag.ue_id] = finish
        else:
            uav_available[selected] = finish
        return score

    # B0 仅收窄本 DAG 后续计算范围，保留原物理候选供排序与路由使用。
    allowed = snapshot.candidates.copy()
    if scope == "B":
        allowed = {}
        relative = {k: [] for k in dags}
        for key, _ in order:
            relative[key[0]].append(key)

    def options(key, devices):
        physical = snapshot.choices(key)
        if scope == "A":
            task = snapshot.tasks.get(key)
            return tuple(d for d in physical if d in devices[:2] or (task and d == task.device))
        if scope == "C":
            return physical
        return tuple(d for d in devices if d in physical)

    finishes, assignments = {}, {}
    placements = []
    for key, _ in order:
        dag_id = key[0]
        table = tables[snapshot.manager_uav[dags[dag_id].ue_id]]
        if dag_id not in allowed:
            scores = {}
            machines = dict.fromkeys(d for task in relative[dag_id] for d in snapshot.choices(task)[1:])
            for uav in machines:
                temporary = (table[0].copy(), table[1].copy())
                ends, nodes = {}, {}
                delivery = 0.
                for task in relative[dag_id]:
                    score = place(task, options(task, (None, uav)), temporary, ends, nodes)
                    if task not in parents:
                        delivery = max(delivery, score)
                scores[uav] = delivery
            allowed[dag_id] = (None, min(scores, key=scores.get))
            if trials is not None:
                trials[dag_id] = scores
        # 只保留选机结果，按全局顺序从首节点重新估时。
        place(key, options(key, allowed[dag_id]), table, finishes, assignments)
        if scope == "B0" and assignments[key] is not None:
            allowed[dag_id] = (None, assignments[key])
        placements.append((key, assignments[key]))
    return placements


def sample_flight(snapshot: Snapshot, rng: np.random.Generator) -> FlightActions:
    """在单位圆盘内均匀采样，只重抽超长的向量。"""
    actions = rng.uniform(-1., 1., (len(snapshot.uav_positions), 2))
    outside = np.linalg.norm(actions, axis=1) > 1.
    while outside.any():
        actions[outside] = rng.uniform(-1., 1., (outside.sum(), 2))
        outside = np.linalg.norm(actions, axis=1) > 1.
    return actions


def fly_to(snapshot: Snapshot, targets: np.ndarray, settings: Settings) -> FlightActions:
    """按最大水平速度飞向各自目标点。"""
    step = settings.uav.max_speed * settings.uav.flight_duration_s
    return limit_flight((targets - snapshot.uav_positions[:, :2]) / step)


def follow_users(
    snapshot: Snapshot, settings: Settings, rng: np.random.Generator,
) -> FlightActions:
    """飞向关联且被覆盖 UE 的重心，无关联时随机飞。"""
    targets = snapshot.uav_positions[:, :2].copy()
    following = np.zeros(len(snapshot.uav_positions), dtype=bool)
    for uav in range(len(snapshot.uav_positions)):
        associated = (snapshot.manager_uav == uav) & snapshot.coverage[:, uav]
        if associated.any():
            targets[uav] = snapshot.ue_positions[associated, :2].mean(axis=0)
            following[uav] = True
    flight = sample_flight(snapshot, rng)
    flight[following] = fly_to(snapshot, targets, settings)[following]
    return flight


def _pair_targets(snapshot: Snapshot, targets: np.ndarray) -> np.ndarray:
    """枚举目标排列，选择水平总距离最小的配对。"""
    order = min(
        permutations(range(len(targets))),
        key=lambda indices: sum(
            np.linalg.norm(snapshot.uav_positions[uav, :2] - targets[target])
            for uav, target in enumerate(indices)
        ),
    )
    return targets[np.asarray(order)]


def plan_grid(snapshot: Snapshot, settings: Settings) -> np.ndarray:
    """生成四个四分点和中心点，并按最短总距离配对。"""
    side = settings.region.side_length_m
    targets = side * np.asarray([
        (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75), (0.5, 0.5),
    ])
    return _pair_targets(snapshot, targets)


def plan_static(
    snapshot: Snapshot, router: Router, region: Region, settings: Settings,
) -> np.ndarray:
    """按新增覆盖权重贪心选择五个静态目标点，再配对。"""
    coordinates = np.arange(0.0, settings.region.side_length_m + 1.0, 10.0)
    targets = np.asarray([(x, y) for y in coordinates for x in coordinates])
    positions = np.column_stack((
        targets, np.full(len(targets), settings.uav.altitude_m),
    ))
    coverage = np.asarray([
        [router.can_upload(ue, uav) for ue in snapshot.ue_positions]
        for uav in positions
    ])
    weights = np.where(
        region.get_region_ids(snapshot.ue_positions) == 1,
        settings.region.arrival_multiplier,
        1.0,
    )
    uncovered = np.ones(len(snapshot.ue_positions), dtype=bool)
    selected = []
    for _ in range(settings.uav.count):
        gains = (coverage[:, uncovered] * weights[uncovered]).sum(axis=1)
        gains[selected] = -1.0
        target = int(np.argmax(gains))
        selected.append(target)
        uncovered &= ~coverage[target]
    return _pair_targets(snapshot, targets[np.asarray(selected)])

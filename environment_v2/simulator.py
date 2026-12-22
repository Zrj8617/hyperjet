"""连接到达、动作校验、时隙执行与实体移动，向方法层返回快照和物理结果。"""

import numpy as np

from .communication.channel_model import ChannelModel
from .communication.routing import Router
from .contracts import DAGOffer, FlightActions, Placements, Snapshot
from .entities.region import Region
from .entities.uav import UAV
from .entities.user import UE
from .random_streams import RandomStreams
from .runtime.event_runtime import EventRuntime
from .runtime.slot_result import CompletedDAG, SlotResult, TimedOutDAG
from .settings import Settings
from .workload.arrival import ArrivalProcess


class Simulator:
    """按 reset/step 推进同一回合的到达、执行与移动。"""

    runtime_class = EventRuntime

    def __init__(self, settings: Settings):
        """保存已读取的环境配置并建立只读路由计算器。"""
        self.settings = settings
        self.router = Router(
            ChannelModel(settings.channel),
            settings.user.transmit_power_w, settings.uav.transmit_power_w,
        )
    # 初始化一个episode
    def reset(self, seed: int, episode: int) -> Snapshot:
        """重建随机流和实体，生成第零时隙到达并返回快照。"""
        self.streams = RandomStreams(seed, episode) 
        self.region = Region.create(self.settings.region, self.streams.scene) 
        self.uav = UAV.create(self.settings.uav, self.settings.region, self.streams.scene)
        user_region, user_rng = self.region, self.streams.scene
        if self.settings.user.stationary:
            # 固定布局不依赖采样进程首次拿到的回合编号。
            user_rng = RandomStreams(seed, 0).scene
            user_region = Region.create(self.settings.region, user_rng)
        self.ue = UE.create(
            self.settings.user, self.settings.region, user_region, user_rng,
        )
        self.arrival = ArrivalProcess(self.settings, self.region, self.streams)
        self.runtime = self.runtime_class(
            self.settings, self.router, self.ue.positions, self.uav.positions,
        )
        self.snapshot = self._make_snapshot(0)
        return self.snapshot
    # 为指定时隙生成快照
    def _make_snapshot(self, slot: int) -> Snapshot: #准备当前时隙给方法层看的信息
        dags = self.arrival.generate(slot, self.ue.positions)
        manager_uav = np.array([ # 计算每个UE的管理UAV
            self.router.nearest_uav(position, self.uav.positions) for position in self.ue.positions
        ], dtype=np.int64)
        coverage = np.array([# 每个UE能否上传到每架UAV，行UE、列UAV
            [self.router.can_upload(ue, uav) for uav in self.uav.positions]
            for ue in self.ue.positions
        ], dtype=bool)
        adjacency = np.array([# 计算每个UAV之间是否能互相通信，行和列都代表UAV
            [self.router.in_air_range(source, target) for target in self.uav.positions]
            for source in self.uav.positions
        ], dtype=bool)
        candidates = {} # 为每个DAG计算其候选执行节点
        old_dags, tasks, data = self.runtime.get_progress()
        for dag in (*dags, *old_dags):
            manager = int(manager_uav[dag.ue_id]) #dag.ue_id是这个DAG所属的UE编号
            if coverage[dag.ue_id, manager]:
                neighbors = tuple(
                    int(index) for index in np.flatnonzero(adjacency[manager]) if index != manager
                )
                candidates[dag.id] = (None, manager, *neighbors) #None是本地
        return Snapshot(
            slot, self.uav.positions, self.ue.positions, dags,
            manager_uav, coverage, adjacency, candidates,
            *self.runtime.get_backlogs(), old_dags, tasks, data,
        )

    def _validate_placements(self, placements: Placements) -> tuple[Placements, set[int], int]:
        snapshot = self.snapshot
        dag_ids = {dag.id for dag in (*snapshot.new_dags, *snapshot.old_dags)}
        expected = {(dag_id, node) for dag_id, nodes in snapshot.decisions.items() for node in nodes}
        seen = set()
        invalid_dags = set()
        errors = 0
        for key, execution_node in placements:#检查执行分配是否合法
            dag_id, _ = key
            if key not in expected: # 这是一条不该提交的子任务分配
                errors += 1
                if dag_id in dag_ids:# 判断它能否归属到本时隙某个 DAG
                    invalid_dags.add(dag_id)
                continue
            if key in seen or execution_node not in snapshot.choices(key):
                errors += 1
                invalid_dags.add(dag_id)
            seen.add(key)
        missing = expected - seen # 找到完全没提交的任务
        errors += len(missing)
        invalid_dags.update(dag_id for dag_id, _ in missing)
        valid = [
            (key, node) for key, node in placements
            if key in expected and key[0] not in invalid_dags
        ]# 只留合法DAG的条目，保持原顺序
        for dag in snapshot.new_dags:# 覆盖外的DAG不由方法层分配，全部放UE（None）
            if dag.id not in snapshot.candidates and dag.id not in invalid_dags:
                valid.extend(((dag.id, node), None) for node in range(dag.num_tasks))
        return valid, invalid_dags, errors

    def step(# 真正执行一个时隙
        self, flight_actions: FlightActions, placements: Placements,
    ) -> tuple[SlotResult, Snapshot | None]:
        """校验并执行本时隙动作，移动实体，返回物理结果和下一时隙快照。"""
        if flight_actions.shape != (self.settings.uav.count, 2):
            raise ValueError("飞行动作形状必须为 (UAV 数量, 2)")
        if not np.isfinite(flight_actions).all():
            raise ValueError("飞行动作必须为有限向量")
        valid, invalid_dags, errors = self._validate_placements(placements) # 校验任务分配的合法性
        snapshot = self.snapshot # 获取当前时隙的快照
        runtime = self.runtime
        scheduling = self.settings.scheduling
        offers = tuple(
            DAGOffer(
                dag.id, dag.ue_id, dag.arrival_time_s, dag.deadline_time_s,
                dag.id in snapshot.candidates, int(snapshot.manager_uav[dag.ue_id]),
            )
            for dag in snapshot.new_dags
        )
        invalid_old = runtime.cancel_invalid(invalid_dags) if invalid_dags else []
        runtime.admit([
            (dag, offer.manager_uav) for dag, offer in zip(snapshot.new_dags, offers)
            if dag.id not in invalid_dags
        ], valid)
        runtime.advance((snapshot.slot + 1) * scheduling.slot_duration_s)
        flights = self.uav.apply_flight_actions(flight_actions, self.settings.uav, self.settings.region)
        self.ue.move(self.settings.user, self.settings.region, self.region, self.streams.mobility) # 更新UE位置
        runtime.refresh_positions(self.ue.positions, self.uav.positions)
        completed = tuple(
            CompletedDAG(record.dag.id, record.dag.arrival_time_s, record.finish_time_s)
            for record in runtime.completed
        )
        timed_out = tuple(
            TimedOutDAG(offer.dag_id, offer.arrival_time_s, offer.arrival_time_s)
            for offer in offers if offer.dag_id in invalid_dags
        ) + tuple(
            TimedOutDAG(record.dag.id, record.dag.arrival_time_s, record.settled_time_s)
            for record in (*invalid_old, *runtime.expired)
        )
        done = snapshot.slot + 1 == scheduling.episode_slots
        result = SlotResult(
            offers=offers, completed_dags=completed, timed_out_dags=timed_out,
            compute_energy_j=runtime.compute_energy_j, tx_energy_j=runtime.tx_energy_j,
            return_energy_j=runtime.return_energy_j, ue_tx_energy_j=runtime.ue_tx_energy_j,
            flights=flights, flight_energy_j=sum(flight.energy_j for flight in flights),
            active_ids=tuple(runtime.dag_runtimes),
            invalid_placements=errors, finished_tasks=runtime.finished_tasks,
            active_dags=len(runtime.dag_runtimes), done=done,
        )
        if done:
            return result, None
        self.snapshot = self._make_snapshot(snapshot.slot + 1)
        return result, self.snapshot

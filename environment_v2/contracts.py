"""环境动作与 DAG 到达记录；不负责执行。"""
# 定义方法层和环境之间传递的数据格式
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from .communication.routing import Hop
from .types import TaskKey, TaskStatus
from .workload.dag_generator import DAG


FlightActions: TypeAlias = NDArray[np.float64]
# 形状 (UAV 数量, 2)，有限水平向量由环境沿原方向统一限长。
Placement: TypeAlias = tuple[TaskKey, int | None]
Placements: TypeAlias = list[Placement]
# None 表示该 DAG 的 UE；列表按 ERS 全局排序，决定入口输入的进队顺序。
# 无覆盖的新 DAG 补本地，旧 DAG 沿用原计划。


@dataclass(frozen=True)
class DAGOffer:
    """本时隙生成并立即生效的 DAG 到达记录。"""

    dag_id: int
    ue_id: int
    arrival_time_s: float
    deadline_time_s: float
    covered: bool
    manager_uav: int


@dataclass(frozen=True)
class TaskView:
    """旧节点的设备、状态及正在计算的剩余秒数。"""

    device: int | None
    status: TaskStatus
    remaining_s: float
    remaining_cycles: float


@dataclass(frozen=True)
class DataView:
    """完整持有者和各目标尚未完成的逐跳进度，空路径表示待选路。"""

    holders: tuple[int | None, ...]
    paths: dict[int | None, tuple[tuple[Hop, float], ...]]


@dataclass(frozen=True)
class Snapshot:
    """本时隙的方法层只读视图；位置数组直接引用实体，留存需自行拷贝。"""

    slot: int
    uav_positions: NDArray[np.float64]
    ue_positions: NDArray[np.float64]
    new_dags: list[DAG]
    manager_uav: NDArray[np.int64]
    coverage: NDArray[np.bool_]
    uav_adjacency: NDArray[np.bool_]
    candidates: dict[int, tuple[int | None, ...]]
    ue_cpu_backlog_s: NDArray[np.float64]
    uav_cpu_backlog_s: NDArray[np.float64]
    ue_tx_backlog_bits: NDArray[np.float64]
    uav_tx_backlog_bits: NDArray[np.float64]
    old_dags: tuple[DAG, ...] = ()
    tasks: dict[TaskKey, TaskView] = field(default_factory=dict)
    data: dict[tuple[int, str, int], DataView] = field(default_factory=dict)

    @property
    def decisions(self) -> dict[int, tuple[int, ...]]:
        """按 DAG 列出本轮需要提交的节点，排除仅剩计算或回传的旧任务。"""
        nodes = {d.id: tuple(range(d.num_tasks)) for d in self.new_dags if d.id in self.candidates}
        for dag in self.old_dags:
            if dag.id in self.candidates:
                pending = tuple(i for i in range(dag.num_tasks)
                                if self.tasks[dag.id, i].status in (TaskStatus.WAITING_DATA,
                                                                   TaskStatus.QUEUED_COMPUTE))
                if pending:
                    nodes[dag.id] = pending
        return nodes

    def choices(self, key: TaskKey) -> tuple[int | None, ...]:
        """原设备仅对本节点追加留用资格。"""
        choices = self.candidates[key[0]]
        task = self.tasks.get(key)
        if task and task.device not in choices:
            return (*choices, task.device)
        return choices

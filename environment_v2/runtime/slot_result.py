"""供时隙接口组装的 DAG 终态、子任务数和分项能耗。"""

from dataclasses import dataclass

from ..contracts import DAGOffer
from ..entities.uav import Flight


@dataclass(frozen=True)
class CompletedDAG:
    """按时完成的 DAG，完成时刻包含开启的 sink 回传。"""

    dag_id: int
    arrival_time_s: float
    finish_time_s: float

    @property
    def settled_time_s(self) -> float:
        """返回按时完成的结算时刻。"""
        return self.finish_time_s


@dataclass(frozen=True)
class TimedOutDAG:
    """记录超时或非法分配的结算时刻，实际完成时刻留空。"""

    dag_id: int
    arrival_time_s: float
    settled_time_s: float
    finish_time_s: None = None


@dataclass(frozen=True)
class SlotResult:
    """本时隙到达、终态、步末积压及各类实际能耗。"""

    offers: tuple[DAGOffer, ...]
    completed_dags: tuple[CompletedDAG, ...]
    timed_out_dags: tuple[TimedOutDAG, ...]
    compute_energy_j: float
    tx_energy_j: float
    return_energy_j: float
    flight_energy_j: float
    invalid_placements: int
    finished_tasks: int
    active_dags: int
    done: bool
    ue_tx_energy_j: float = 0.
    flights: tuple[Flight, ...] = ()
    active_ids: tuple[int, ...] = ()

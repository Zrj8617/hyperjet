"""计算团队奖励，逐步日志复用相同分项。"""

from dataclasses import dataclass


REWARD_MODES = ("delay", "energy", "cross_slot", "v1")
CROSS_SLOT_DELAY_COUNT = 60.0
CROSS_SLOT_FLIGHT_REF = 960.0


@dataclass(frozen=True)
class RewardTerms:
    """本步结算时延、活跃时间、飞行能耗和带符号奖励分项。"""

    delay_s: float
    flight_energy_j: float
    delay_reward: float
    energy_reward: float
    completion_reward: float = 0.0
    timeout_reward: float = 0.0
    task_reward: float = 0.0
    active_s: float = 0.0
    transmission_reward: float = 0.0
    boundary_reward: float = 0.0

    @property
    def total(self):
        """返回原始未折扣团队奖励。"""
        return (self.delay_reward + self.energy_reward + self.completion_reward
                + self.timeout_reward + self.task_reward
                + self.transmission_reward + self.boundary_reward)


def settlement_delay(dag):
    """取 DAG 的结算时延，兼容旧单时隙的实际完成记录。"""
    return getattr(dag, "settled_time_s", dag.finish_time_s) - dag.arrival_time_s


def compute_total_delay(result):
    """统计按时及超时 DAG 的结算时延，非法分配立即报错。"""
    if result.invalid_placements != 0:
        raise ValueError(f"invalid_placements={result.invalid_placements}")
    return sum(settlement_delay(dag)
               for dag in (*result.completed_dags, *result.timed_out_dags))


def compute_reward_terms(result, deadline_s, expected_arrivals, *, snapshot=None, reward_mode="delay",
                         delay_count=60.0, flight_energy_ref=960.0):
    """按所选模式一次计算本步奖励及分项。"""
    delay = compute_total_delay(result)
    flight = result.flight_energy_j
    if reward_mode == "v1":
        end = snapshot.slot + 1.
        active = len(snapshot.new_dags) + len(snapshot.old_dags)
        active -= sum(end - d.settled_time_s for d in (*result.completed_dags, *result.timed_out_dags))
        sent = result.ue_tx_energy_j + result.tx_energy_j + result.return_energy_j
        excess = sum(f.excess_m for f in result.flights)
        return RewardTerms(delay, flight, -0.05 * active, -0.1 * flight / 800.,
                           completion_reward=len(result.completed_dags), active_s=active,
                           transmission_reward=-0.1 * sent / 4., boundary_reward=-0.15 * excess / 15.)
    if reward_mode == "cross_slot":
        return RewardTerms(
            delay, flight, -0.5 * delay / CROSS_SLOT_DELAY_COUNT, -0.5 * flight / CROSS_SLOT_FLIGHT_REF,
            2.0 * len(result.completed_dags), -4.0 * len(result.timed_out_dags),
            0.125 * result.finished_tasks,
        )
    if reward_mode == "energy":
        return RewardTerms(delay, flight, -0.5 * delay / (delay_count * deadline_s),
                           -0.5 * flight / flight_energy_ref)
    if reward_mode == "delay":
        return RewardTerms(delay, flight, -delay / (expected_arrivals * deadline_s), 0.0)
    raise ValueError(f"reward_mode={reward_mode}，可选 {REWARD_MODES}")


def compute_reward(result, deadline_s, expected_arrivals, *, snapshot=None, reward_mode="delay",
                   delay_count=60.0, flight_energy_ref=960.0):
    """取所选模式的原始团队奖励。"""
    return compute_reward_terms(result, deadline_s, expected_arrivals,
                                snapshot=snapshot, reward_mode=reward_mode, delay_count=delay_count,
                                flight_energy_ref=flight_energy_ref).total


def compute_penalties(result, deadline_s, expected_arrivals, *, snapshot=None, reward_mode="delay",
                      delay_count=60.0, flight_energy_ref=960.0):
    """返回已加权的时延、飞行能耗惩罚，供奖励与日志共用。"""
    terms = compute_reward_terms(result, deadline_s, expected_arrivals,
                                 snapshot=snapshot, reward_mode=reward_mode, delay_count=delay_count,
                                 flight_energy_ref=flight_energy_ref)
    return -terms.delay_reward, -terms.energy_reward

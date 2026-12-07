"""按全部DAG时延及可选的团队飞行能耗计算奖励。"""


def compute_total_delay(result):
    """统计按时及超时 DAG 的实际时延，非法分配立即报错。"""
    if result.invalid_placements != 0:
        raise ValueError(f"invalid_placements={result.invalid_placements}")
    return sum(dag.finish_time_s - dag.arrival_time_s
               for dag in (*result.completed_dags, *result.timed_out_dags))


def compute_reward(result, deadline_s, expected_arrivals, *, reward_mode="delay",
                   delay_count=60.0, flight_energy_ref=960.0):
    """保留纯时延奖励，能耗版将两项归一化代价各赋权0.5。"""
    delay, energy = compute_penalties(result, deadline_s, expected_arrivals,
                                      reward_mode=reward_mode, delay_count=delay_count,
                                      flight_energy_ref=flight_energy_ref)
    return -(delay + energy)


def compute_penalties(result, deadline_s, expected_arrivals, *, reward_mode="delay",
                      delay_count=60.0, flight_energy_ref=960.0):
    """返回已加权的时延、飞行能耗惩罚，供奖励与日志共用。"""
    delay = compute_total_delay(result)
    if reward_mode == "energy":
        return (0.5 * delay / (delay_count * deadline_s),
                0.5 * result.flight_energy_j / flight_energy_ref)
    return delay / (expected_arrivals * deadline_s), 0.0

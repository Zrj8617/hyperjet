"""训练、评估和基线共用的 episode 指标统计。"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from environment_v2.types import TaskStatus
from methods_v2.mappo.reward import settlement_delay


ENERGY_FIELDS = ("compute_energy_j", "tx_energy_j", "return_energy_j", "ue_tx_energy_j", "flight_energy_j")
SEGMENT_SLOTS = 20


def get_weights(s, f, verify=False):
    """逐机记录 Q019 两种参考时间和联合质心相对计算质心的偏移。"""
    rows = []
    for i, obs in enumerate(f.observations):
        users = (s.manager_uav == i) & s.coverage[:, i]
        weights = f.weights[users]
        c, up, down = weights.sum(axis=0)
        comm = up + down
        total = c + comm
        group = ("empty" if not users.any() else "zero" if not total else "compute" if not comm
                 else "communication" if not c else "both")
        delta = None
        if group == "both":
            relative = s.ue_positions[users, :2] - s.uav_positions[i, :2]
            point = np.average(relative, axis=0, weights=weights[:, 0])
            joint = np.average(relative, axis=0, weights=weights.sum(axis=1))
            if verify:
                np.testing.assert_allclose(obs[23:25] * 415, relative.mean(axis=0), atol=3e-5)
                np.testing.assert_allclose(obs[57:] * 415, joint, atol=3e-5)
            delta = np.linalg.norm(joint - point)
        rows.append(dict(uav=i, group=group, calc=c, up=up, down=down, shift_m=delta,
                         calc_share=c/total if total else None, comm_share=comm/total if total else None))
    return rows


def direction_cosines(snapshot, flight):
    """计算飞行方向与关联且被覆盖 UE 重心方向的余弦。"""
    values = []
    for uav, action in enumerate(flight):
        associated = (snapshot.manager_uav == uav) & snapshot.coverage[:, uav]
        if not associated.any():
            values.append(None)
            continue
        direction = (
            snapshot.ue_positions[associated, :2].mean(axis=0)
            - snapshot.uav_positions[uav, :2]
        )
        denominator = np.linalg.norm(action) * np.linalg.norm(direction)
        values.append(float(np.dot(action, direction) / denominator) if denominator > 0 else None)
    return values


class FlightStats:
    """按二十个时隙一段累计飞行和覆盖统计。"""

    FIELDS = (
        "covered_share", "speed_mps", "user_cosine",
        "lost_share", "crowded_share", "empty_hotspot_share",
    )

    def __init__(self, settings, hotspot_centers, hotspot_radius_m):
        self.settings = settings
        self.hotspot_centers = np.asarray(hotspot_centers)
        self.hotspot_radius_m = hotspot_radius_m
        segments = (settings.scheduling.episode_slots + SEGMENT_SLOTS - 1) // SEGMENT_SLOTS
        self.counts = {field: np.zeros((segments, 2)) for field in self.FIELDS}

    def add(self, snapshot, flight, positions_after):
        """累计当前时隙的六项原始分子和分母。"""
        segment = snapshot.slot // SEGMENT_SLOTS
        uav_count = len(snapshot.uav_positions)
        covered = sum(d.id in snapshot.candidates for d in snapshot.new_dags)
        self.counts["covered_share"][segment] += (covered, len(snapshot.new_dags))

        distance = np.linalg.norm(
            positions_after[:, :2] - snapshot.uav_positions[:, :2], axis=1,
        ).sum()
        duration = uav_count * self.settings.scheduling.slot_duration_s
        self.counts["speed_mps"][segment] += (distance, duration)

        cosines = [value for value in direction_cosines(snapshot, flight) if value is not None]
        self.counts["user_cosine"][segment] += (sum(cosines), len(cosines))

        associated = np.asarray([
            np.sum((snapshot.manager_uav == uav) & snapshot.coverage[:, uav])
            for uav in range(uav_count)
        ])
        self.counts["lost_share"][segment] += (np.sum(associated == 0), uav_count)

        distances = np.linalg.norm(
            positions_after[:, None, :2] - self.hotspot_centers[None, :, :], axis=2,
        )
        hotspot_counts = (distances <= self.hotspot_radius_m).sum(axis=0)
        self.counts["crowded_share"][segment] += (
            np.maximum(hotspot_counts - 1, 0).sum(), uav_count,
        )
        self.counts["empty_hotspot_share"][segment] += (
            np.sum(hotspot_counts == 0), len(self.hotspot_centers),
        )

    @classmethod
    def _report(cls, counts):
        rows = []
        for segment in range(next(iter(counts.values())).shape[0]):
            row = {"start_slot": segment * SEGMENT_SLOTS}
            for field in cls.FIELDS:
                numerator, denominator = counts[field][segment]
                row[field] = float(numerator / denominator) if denominator > 0 else None
            rows.append(row)
        return rows

    def report(self):
        """返回当前 episode 的各段统计，末段按实际步数累计。"""
        return self._report(self.counts)

    @classmethod
    def combine(cls, items):
        """先合并多个 episode 的分子分母，再计算各段比例。"""
        counts = {
            field: sum((item.counts[field] for item in items), np.zeros_like(items[0].counts[field]))
            for field in cls.FIELDS
        }
        return cls._report(counts)


@dataclass
class StepCounts:
    """区分环境步、允许到达步与实际产生的 DAG 数。"""

    env_steps: int = 0
    arrival_env_steps: int = 0
    dag_arrivals: int = 0

    def add(self, results):
        """累加同一来源的这一批环境结果。"""
        for result in results:
            self.env_steps += 1
            self.arrival_env_steps += result["step"]["arrival_open"]
            self.dag_arrivals += result["step"]["arrivals"]


STAGES = ("remaining", "unstarted", "eligible", "alternative", "changed")


def count_coverage(snapshot):
    """新到达、仍活动的旧任务按 DAG 计，用户单独按人次计。"""
    mask = snapshot.coverage.any(axis=1)
    arrivals, old = snapshot.new_dags, snapshot.old_dags
    a = sum(bool(mask[d.ue_id]) for d in arrivals)
    b = sum(bool(mask[d.ue_id]) for d in old)
    return dict(offers=len(arrivals), covered_offers=a, old_dags=len(old), covered_old=b,
                all_dags=len(arrivals) + len(old), covered_all=a + b,
                user_count=len(mask), covered_users=int(mask.sum()))


def count_changes(snapshot, placements, unique):
    """每步记录可选与实际换机，去重时取原节点首次进入该项时的剩余周期。"""
    plan = dict(placements)
    counts, changes = Counter(), []
    for key, task in snapshot.tasks.items():
        if task.status == TaskStatus.FINISHED:
            continue
        stages = ["remaining"]
        if task.status != TaskStatus.RUNNING:
            stages.append("unstarted")
            if key in plan:
                stages.append("eligible")
                if any(d != task.device for d in snapshot.choices(key)):
                    stages.append("alternative")
                if plan[key] != task.device:
                    stages.append("changed")
                    changes.append((*key, task.device, plan[key]))
        for stage in stages:
            counts[stage] += 1
            counts[stage + "_cycles"] += task.remaining_cycles
            unique[stage].setdefault(key, task.remaining_cycles)
    return counts, changes


def report_changes(counts):
    """以旧 DAG 全部剩余周期（含运行余量）为分母。"""
    total = counts["remaining_cycles"]
    return {k: dict(nodes=counts[k], cycles=counts[k + "_cycles"],
                    share=counts[k + "_cycles"] / total if total else None) for k in STAGES}


class EpisodeMetrics:
    """按到达归属登记每个 DAG，并在终态发生时累计指标。"""

    def __init__(self, scheduling=None):
        """建立独立回合账本及提前四步截取的到达窗口。"""
        arrival_slots = scheduling.arrival_slots if scheduling else 200
        slot_duration_s = scheduling.slot_duration_s if scheduling else 1.0
        self._early_cutoff_s = (arrival_slots - 4) * slot_duration_s
        self.coverage = Counter()
        self.changes = Counter()
        self.unique = {stage: {} for stage in STAGES}
        self._pending = {}
        self._settled = set()
        self.offers = self.completed = self.timed_out = self.invalid = 0
        self.early_offers = self.early_completed = self.early_timed_out = 0
        self.early_delay_s = 0.
        self.covered_offers = self.covered_completed = self.covered_timed_out = 0
        self.uncovered_offers = self.uncovered_completed = self.uncovered_timed_out = 0
        self.delay_s = self.covered_delay_s = self.uncovered_delay_s = 0.0
        self.completed_delay_s = self.timed_out_delay_s = 0.0
        self.covered_tasks = self.task_ue = self.task_manager = self.task_neighbor = 0
        self.finished_tasks = 0
        self.reward = 0.0
        self.energy = {name: 0.0 for name in ENERGY_FIELDS}

    def add(self, snapshot, result, placements, *, capture=False):
        """按到达记录统计终态；需要写逐步日志时带回完整归属。"""
        if result.invalid_placements:
            self.invalid += result.invalid_placements
            raise ValueError(f"invalid_placements={result.invalid_placements}")
        coverage = count_coverage(snapshot)
        self.coverage.update(coverage)
        counts, moves = count_changes(snapshot, placements, self.unique)
        self.changes.update(counts)
        self.step = dict(**coverage, reassignment=report_changes(counts), moves=moves)
        self.offers += len(result.offers)
        for offer in result.offers:
            if offer.dag_id in self._pending or offer.dag_id in self._settled:
                raise ValueError(f"重复到达 DAG {offer.dag_id}")
            self._pending[offer.dag_id] = offer
            self.early_offers += offer.arrival_time_s < self._early_cutoff_s
            if offer.covered:
                self.covered_offers += 1
            else:
                self.uncovered_offers += 1
        self.completed += len(result.completed_dags)
        self.timed_out += len(result.timed_out_dags)
        settlements = []
        for completed, dags in ((True, result.completed_dags), (False, result.timed_out_dags)):
            for dag in dags:
                if dag.dag_id in self._settled:
                    raise ValueError(f"重复终态 DAG {dag.dag_id}")
                if dag.dag_id not in self._pending:
                    raise ValueError(f"终态缺少到达记录 DAG {dag.dag_id}")
                offer = self._pending.pop(dag.dag_id)
                self._settled.add(dag.dag_id)
                delay = settlement_delay(dag)
                self.delay_s += delay
                if offer.covered:
                    self.covered_completed += completed
                    self.covered_timed_out += not completed
                    self.covered_delay_s += delay
                else:
                    self.uncovered_completed += completed
                    self.uncovered_timed_out += not completed
                    self.uncovered_delay_s += delay
                if offer.arrival_time_s < self._early_cutoff_s:
                    self.early_completed += completed
                    self.early_timed_out += not completed
                    self.early_delay_s += delay
                if completed:
                    self.completed_delay_s += delay
                else:
                    self.timed_out_delay_s += delay
                if capture:
                    settlements.append(dict(dag_id=dag.dag_id, covered=offer.covered,
                                            manager_uav=offer.manager_uav,
                                            status="completed" if completed else "timed_out",
                                            settled_time_s=dag.settled_time_s,
                                            finish_time_s=dag.finish_time_s))
        if len(self._pending) != result.active_dags or self._pending.keys() != set(result.active_ids):
            raise ValueError(f"slot={snapshot.slot} 活动 DAG 对账失败，待结算 {len(self._pending)}，"
                             f"环境活动 {result.active_dags}")
        if result.done:
            self._settled.clear()
        managers = {dag.id: snapshot.manager_uav[dag.ue_id] for dag in (*snapshot.new_dags, *snapshot.old_dags)}
        for (dag_id, _), node in placements:
            self.covered_tasks += 1
            if node is None:
                self.task_ue += 1
            elif node == managers[dag_id]:
                self.task_manager += 1
            else:
                self.task_neighbor += 1
        self.finished_tasks += result.finished_tasks
        for name in ENERGY_FIELDS:
            self.energy[name] += getattr(result, name)
        return settlements

    def report(self):
        """返回 episode 日志所需的指标和原始计数。"""
        return summarize([self])


def summarize(episodes):
    """DAG 和子任务按总数聚合，回报与能耗取 episode 均值。"""
    def total(field):
        return sum(getattr(item, field) for item in episodes)

    def mean(numerator, denominator):
        return numerator / denominator if denominator else None

    groups = {}
    for prefix in ("", "covered_", "uncovered_", "early_"):
        offers = total(prefix + "offers")
        completed = total(prefix + "completed")
        timed_out = total(prefix + "timed_out")
        pending = offers - completed - timed_out
        delay = total(prefix + "delay_s")
        groups.update({
            prefix + "offers": offers,
            prefix + "completed": completed,
            prefix + "timed_out": timed_out,
            prefix + "pending": pending,
            prefix + "on_time_rate": mean(completed, offers),
            prefix + "timeout_rate": mean(timed_out, offers),
            prefix + "pending_rate": mean(pending, offers),
            prefix + "total_delay_s": delay,
            prefix + "average_delay_s": mean(delay, offers),
        })
    coverage = sum((e.coverage for e in episodes), Counter())
    coverage_rows = {}
    for name, covered, n in (("new", "covered_offers", "offers"), ("old", "covered_old", "old_dags"),
                             ("all", "covered_all", "all_dags"), ("ue", "covered_users", "user_count")):
        coverage_rows[name] = dict(covered=coverage[covered], total=coverage[n],
                                   rate=mean(coverage[covered], coverage[n]))
    unique = Counter()
    for e in episodes:
        for stage, nodes in e.unique.items():
            unique[stage] += len(nodes)
            unique[stage + "_cycles"] += sum(nodes.values())
    distinct = report_changes(unique)
    for stage in STAGES:
        distinct[stage]["dags"] = sum(len({key[0] for key in e.unique[stage]}) for e in episodes)
    covered_tasks = total("covered_tasks")
    return dict(
        episode_return=float(np.mean([item.reward for item in episodes])),
        **groups,
        coverage=coverage_rows,
        reassignment=report_changes(sum((e.changes for e in episodes), Counter())),
        distinct=distinct,
        completed_delay_s=total("completed_delay_s"),
        timed_out_delay_s=total("timed_out_delay_s"),
        completed_average_delay_s=mean(total("completed_delay_s"), groups["completed"]),
        timed_out_average_delay_s=mean(total("timed_out_delay_s"), groups["timed_out"]),
        covered_share=mean(groups["covered_offers"], groups["offers"]),
        finished_tasks=total("finished_tasks"),
        covered_tasks=covered_tasks,
        covered_task_ue_share=mean(total("task_ue"), covered_tasks),
        covered_task_manager_share=mean(total("task_manager"), covered_tasks),
        covered_task_neighbor_share=mean(total("task_neighbor"), covered_tasks),
        invalid_placements=total("invalid"),
        **{name: float(np.mean([item.energy[name] for item in episodes])) for name in ENERGY_FIELDS},
    )

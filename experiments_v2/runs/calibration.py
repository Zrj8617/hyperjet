"""六组网格飞行标定，按回合配对并统计实际计算与逐跳传输。"""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.communication.channel_model import ChannelModel, LinkType
from environment_v2.communication.routing import Router
from environment_v2.contracts import Snapshot
from environment_v2.runtime.event_runtime import EventRuntime
from environment_v2.settings import load_settings
from environment_v2.simulator import Simulator
from environment_v2.workload.dag_generator import DAG
from experiments_v2.runs.metrics import EpisodeMetrics, FlightStats, summarize
from methods_v2.baselines.policies import choose_backlog, choose_fixed, choose_heft, fly_to, plan_grid
from methods_v2.ers import ERS


# 组号、放置、整条 DAG 的周期上下界、全网带宽。
GROUPS = {
    1: (choose_fixed, 1.2e9, 1.8e9, 20e6),
    2: (choose_heft, 1.2e9, 1.8e9, 20e6),
    3: (choose_backlog, 1.2e9, 1.8e9, 20e6),
    4: (choose_backlog, 1.1e9, 1.3e9, 20e6),
    5: (choose_backlog, 1.2e9, 1.8e9, 30e6),
    6: (choose_backlog, 1.1e9, 1.3e9, 30e6),
}
EPISODES = range(10)
STEPS = 200
DIRECTIONS = [kind.value for kind in LinkType]


def group_settings(base, group):
    """只覆盖计算量区间和共享带宽。"""
    _, low, high, bandwidth = GROUPS[group]
    return base._replace(dag=replace(base.dag, min_cycles=low, max_cycles=high),
                         channel=replace(base.channel, total_bandwidth_hz=bandwidth))


def write_json(path, data):
    """保存可复核的配置或统计结果。"""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def ratio(value, count):
    """无样本时保留空值。"""
    return value / count if count else None


class MeteredRuntime(EventRuntime):
    """只读事件间的活动发送集合，记录每跳实际占用秒数。"""

    def __init__(self, *args):
        super().__init__(*args)
        self.hop_seconds = Counter()
        self.sending = Counter()

    def _advance_clock(self, at):
        dt = at - self.now
        if dt:
            self.hop_seconds[len(self._active_transfers)] += dt
            for job in self._active_transfers.values():
                self.sending[job.transfer_id] += dt
        super()._advance_clock(at)


class GridSimulator(Simulator):
    """沿用原始 reset 和 step，仅在标定中记录通信占用。"""

    runtime_class = MeteredRuntime


class Pairing:
    """同一回合按字段比对步首外生样本、飞行和两档工作量。"""

    def __init__(self):
        self.frames = {}
        self.work = {}

    def compare(self, snapshot, centers, settings):
        """留存会原地更新的位置，按原始字段核对其余数据。"""
        slot = snapshot.slot
        frame = dict(ue=snapshot.ue_positions.copy(), uav=snapshot.uav_positions.copy(),
                     hotspots=centers.copy(), coverage=snapshot.coverage, manager=snapshot.manager_uav,
                     adjacency=snapshot.uav_adjacency,
                     candidates={d.id: snapshot.candidates.get(d.id) for d in snapshot.new_dags},
                     dags=[(d.id, d.ue_id, d.arrival_time_s, d.deadline_time_s, d.num_tasks,
                            d.edges, d.levels.tolist(), d.input_bits.tolist(), d.output_bits.tolist())
                           for d in snapshot.new_dags])
        reference = self.frames.setdefault(slot, frame)
        if frame is not reference:
            for key in frame:
                actual, expected = frame[key], reference[key]
                if isinstance(actual, np.ndarray):
                    np.testing.assert_array_equal(actual, expected, err_msg=f"slot={slot} {key}")
                else:
                    assert actual == expected, (slot, key, actual, expected)
        low, high = settings.dag.min_cycles, settings.dag.max_cycles
        for dag in snapshot.new_dags:
            key = (dag.id, low, high)
            cycles = dag.cpu_cycles
            other = self.work.setdefault(key, cycles)
            if other is not cycles:
                np.testing.assert_array_equal(cycles, other, err_msg=f"同档 DAG {dag.id}")
            elif (low, high) != GROUPS[1][1:3]:
                # 每条轻档任务首次出现时，与同回合常规档比较。
                a, b = GROUPS[1][1:3]
                regular = self.work[dag.id, a, b]
                u = (cycles.sum() - low) / (high - low)
                expected = (regular.sum() - a) / (b - a)
                assert math.isclose(u, expected, abs_tol=1e-12), (dag.id, u, expected)
                np.testing.assert_allclose(cycles / cycles.sum(), regular / regular.sum(),
                                           rtol=1e-12, atol=0, err_msg=f"节点占比 DAG {dag.id}")


class Readings:
    """按实际终态登记一次，未结任务只在 200 秒截断时登记。"""

    def __init__(self, settings):
        self.settings = settings
        self.cpu = {f"uav{i}": Counter() for i in range(settings.uav.count)}
        self.cpu["ue"] = Counter()
        self.device_wait = Counter()
        self.links = {name: Counter() for name in DIRECTIONS}
        self.unrouted = Counter()
        self.wait = Counter()
        self.totals = Counter()
        self.grid = Counter()
        self.over = Counter()
        self.covered = set()
        self.records = {}
        self.arrived = None
        self.steps = []

    def begin(self, snapshot, runtime, targets):
        """记录决策前的积压与第一次五机全部到位的步首。"""
        if targets is not None and self.arrived is None and np.allclose(snapshot.uav_positions[:, :2], targets, atol=1e-9, rtol=0):
            self.arrived = snapshot.slot
        self.covered.update(d.id for d in snapshot.new_dags if d.id in snapshot.candidates)
        backlog, waiting = self.read_backlog(runtime)
        total = snapshot.ue_tx_backlog_bits.sum() + snapshot.uav_tx_backlog_bits.sum()
        assert math.isclose(sum(backlog.values()) + sum(waiting.values()), total, abs_tol=1e-6), (backlog, waiting, total)
        for key in DIRECTIONS:
            self.links[key]["backlog_bits"] += backlog[key]
        self.unrouted.update(waiting)
        for i, seconds in enumerate(snapshot.uav_cpu_backlog_s):
            self.cpu[f"uav{i}"]["backlog_s"] += seconds
        self.cpu["ue"]["backlog_s"] += snapshot.ue_cpu_backlog_s.sum()
        self.steps.append(dict(slot=snapshot.slot, uav_s=snapshot.uav_cpu_backlog_s.tolist(),
                               ue_s=snapshot.ue_cpu_backlog_s.tolist(), links_bits=dict(backlog),
                               unrouted_bits=dict(waiting)))

    @staticmethod
    def read_backlog(runtime):
        """按方向和未选路发送端统计剩余数据。"""
        backlog = Counter()
        for hop, channel in runtime.channels.items():
            bits = sum(job.remaining_bits for job in channel.queued)
            if channel.active is not None:
                bits += channel.active.remaining_bits
            backlog[hop.link_type.value] += bits
        waiting = Counter()
        for data in runtime._waiting_routes:
            waiting["ue" if data.source is None else "uav"] += data.bits
        return backlog, waiting

    def record(self, record, runtime):
        """核对计算周期并按到达时的覆盖和部署状态归组。"""
        dag = record.dag
        assert dag.id not in self.records, dag.id
        status = "pending" if record.settled_time_s is None else record.status.value
        end = STEPS if status == "pending" else record.settled_time_s
        covered = dag.id in self.covered
        grid = self.arrived is not None and self.arrived <= dag.arrival_time_s < 196
        if grid:
            self.grid[status] += 1
            if status != "pending":
                self.grid["delay_s"] += end - dag.arrival_time_s
        local = 0.
        busy = 0.
        for task in record.tasks.values():
            node = task.execution_node
            cpu = self.cpu["ue" if node is None else f"uav{node}"]
            if node is None and covered:
                local += task.cpu_cycles
            ready, start = task.ready_time_s, task.start_time_s
            if task.predecessors:
                self.wait["nodes"] += 1
                # 重新等数据前已经排过的 CPU 队列单独记账。
                queued = sum(left - entered for _, entered, left in task.past_queues)
                self.wait["predecessor_s"] += (ready if ready is not None else end) - dag.arrival_time_s - queued
                self.wait["not_ready"] += int(ready is None)
            for device, entered, left in task.past_queues:
                prior = self.cpu["ue" if device is None else f"uav{device}"]
                prior.update(ready=1, withdrawn=1, queue_s=left - entered)
                self.device_wait[f"ue{dag.ue_id}" if device is None else f"uav{device}"] += left - entered
                if task.predecessors:
                    self.wait.update(ready=1, withdrawn=1, queue_s=left - entered)
            if ready is not None:
                queue = (start if start is not None else end) - ready
                self.device_wait[f"ue{dag.ue_id}" if node is None else f"uav{node}"] += queue
                cpu["ready"] += 1
                cpu["queue_s"] += queue
                cpu["not_started"] += int(start is None)
                if task.predecessors:
                    self.wait["ready"] += 1
                    self.wait["queue_s"] += queue
                    self.wait["not_started"] += int(start is None)
            if start is not None:
                dt = (task.finish_time_s if task.finish_time_s is not None else end) - start
                cpu["busy_s"] += dt
                if node is not None:
                    busy += dt
        uav = self.settings.uav
        cycles = busy * uav.cpu_frequency_hz
        energy_cycles = record.compute_energy_j / (uav.kappa * uav.cpu_frequency_hz ** 2)
        assert math.isclose(cycles, energy_cycles, abs_tol=1e-3), (dag.id, cycles, energy_cycles)
        self.totals[status] += cycles
        seconds = local / self.settings.user.cpu_frequency_hz if covered else None
        over = covered and seconds > dag.deadline_duration_s
        if over:
            self.over[status] += 1
            assert status != "completed", (dag.id, seconds, dag.deadline_duration_s)
        self.records[dag.id] = dict(dag_id=dag.id, arrival_s=dag.arrival_time_s, covered=covered,
                                    deployed=grid, deadline_s=dag.deadline_time_s, status=status,
                                    settled_s=record.settled_time_s, uav_cycles=cycles,
                                    assigned_local_s=seconds, over_limit=bool(over))
        for paths, job in record.iter_hops():
            if job.source_ready_s is not None:
                self.record_hop(paths, job, runtime, end)

    def record_hop(self, paths, job, runtime, end):
        """按已入队的物理跳统计，返回本跳实际累计量。"""
        link = self.links[job.hop.link_type.value]
        stop = job.finish_time_s if job.finish_time_s is not None else end
        if job.cancelled_s is not None:
            stop = job.cancelled_s
        start = job.start_time_s if job.start_time_s is not None else stop
        sent = runtime.sending.pop(job.transfer_id, 0.)
        assert math.isclose(sent, job.sending_s, abs_tol=1e-9)
        paused = stop - start - sent
        assert paused >= -1e-9, (job.transfer_id, paused)
        values = dict(jobs=1, energy_j=job.tx_energy_j, sent_bits=job.payload_bits - job.remaining_bits,
                      queue_s=start - job.source_ready_s, paused_s=max(0., paused), sending_s=sent)
        link.update(values)
        return values

    def verify(self, runtime, metrics):
        """核对截断、各端时长、能耗与逐跳累积量。"""
        active = set(runtime.dag_runtimes)
        pending = {key for key, row in self.records.items() if row["status"] == "pending"}
        assert active == pending and len(self.records) == metrics.offers, (active, pending, len(self.records), metrics.offers)
        counts = Counter(row["status"] for row in self.records.values())
        assert (counts["completed"], counts["timed_out"]) == (metrics.completed, metrics.timed_out), counts
        assert len(self.covered) == metrics.covered_offers and not self.grid["pending"], (len(self.covered), self.grid)
        for name, cpu in self.cpu.items():
            assert cpu["busy_s"] <= STEPS * (self.settings.user.count if name == "ue" else 1) + 1e-8, (name, cpu)
        uav = self.settings.uav
        energy = sum(self.totals.values()) * uav.kappa * uav.cpu_frequency_hz ** 2
        assert math.isclose(energy, metrics.energy["compute_energy_j"], abs_tol=1e-8), (energy, metrics.energy)
        assert not runtime.sending and math.isclose(sum(runtime.hop_seconds.values()), STEPS), runtime.hop_seconds
        active_s = sum(k * v for k, v in runtime.hop_seconds.items())
        sent_s = sum(row["sending_s"] for row in self.links.values())
        assert math.isclose(active_s, sent_s, abs_tol=1e-8), (active_s, sent_s)
        self.hops = runtime.hop_seconds


def report_group(items):
    """单回合和多回合共用原始量合并口径，能耗按回合平均。"""
    metrics, flights, readings = zip(*items)
    report = summarize(metrics)
    report.pop("episode_return")
    report["flight_segments"] = FlightStats.combine(flights)
    report["placement_counts"] = {key: sum(getattr(m, key) for m in metrics)
                                  for key in ("task_ue", "task_manager", "task_neighbor")}
    assert sum(report["placement_counts"].values()) == report["covered_tasks"], report
    seconds = STEPS * len(items)
    report.update(episodes=len(items), env_steps=seconds, grid_start_s=[r.arrived for r in readings])
    for prefix in ("", "early_", "covered_", "uncovered_"):
        assert report[prefix + "offers"] == sum(report[prefix + k] for k in ("completed", "timed_out", "pending")), report
    assert report["early_pending"] == report["invalid_placements"] == 0, report

    def combine(rows):
        merged = Counter()
        for row in rows:
            merged.update(row)
        return merged

    grid = combine(r.grid for r in readings)
    n = grid["completed"] + grid["timed_out"] + grid["pending"]
    report["deployed"] = dict(offers=n, completed=grid["completed"], timed_out=grid["timed_out"],
                              pending=grid["pending"], on_time_rate=ratio(grid["completed"], n),
                              timeout_rate=ratio(grid["timed_out"], n), pending_rate=ratio(grid["pending"], n),
                              total_delay_s=grid["delay_s"], average_delay_s=ratio(grid["delay_s"], n))
    over = combine(r.over for r in readings)
    report["over_limit"] = dict(count=sum(over.values()), covered=report["covered_offers"],
                                share=ratio(sum(over.values()), report["covered_offers"]),
                                timed_out=over["timed_out"], pending=over["pending"], completed=over["completed"])
    cycles = combine(r.totals for r in readings)
    total = sum(cycles.values())
    report["uav_cycles"] = dict(total=total, completed=cycles["completed"], timed_out=cycles["timed_out"],
                                pending=cycles["pending"], timeout_share=ratio(cycles["timed_out"], total))
    cpu = {}
    for name in readings[0].cpu:
        count = readings[0].settings.user.count if name == "ue" else 1
        data = combine(r.cpu[name] for r in readings)
        cpu[name] = dict(devices=count, busy_s=data["busy_s"], capacity_s=count * seconds,
                         utilization=data["busy_s"] / (count * seconds), ready=data["ready"],
                         withdrawn=data["withdrawn"], not_started=data["not_started"], queue_s=data["queue_s"],
                         mean_queue_s=ratio(data["queue_s"], data["ready"]),
                         mean_backlog_s=data["backlog_s"] / (seconds * count))
    report["cpu"] = cpu
    report["device_wait_s"] = dict(combine(r.device_wait for r in readings))
    wait = combine(r.wait for r in readings)
    report["non_entry"] = dict(nodes=wait["nodes"], not_ready=wait["not_ready"],
                               predecessor_s=wait["predecessor_s"],
                               mean_predecessor_s=ratio(wait["predecessor_s"], wait["nodes"]),
                               ready=wait["ready"], not_started=wait["not_started"],
                               queue_s=wait["queue_s"], mean_queue_s=ratio(wait["queue_s"], wait["ready"]))
    links = {}
    for name in DIRECTIONS:
        data = combine(r.links[name] for r in readings)
        links[name] = dict(jobs=data["jobs"], energy_j=data["energy_j"], sent_bits=data["sent_bits"], sending_s=data["sending_s"],
                           queue_s=data["queue_s"], paused_s=data["paused_s"],
                           mean_backlog_bits=data["backlog_bits"] / seconds)
    report["links"] = links
    unresolved = combine(r.unrouted for r in readings)
    report["unrouted_mean_bits"] = {key: unresolved[key] / seconds for key in ("ue", "uav")}
    hops = combine(r.hops for r in readings)
    report["seconds_by_active_hops"] = dict(hops)
    report["mean_active_hops"] = sum(k * v for k, v in hops.items()) / seconds
    return report


def run_episode(settings, group, episode, pairing, directory):
    """一局完整部署和决策，输出逐步积压及逐 DAG 终态。"""
    simulator = GridSimulator(settings)
    snap = simulator.reset(1, episode)
    runtime = simulator.runtime
    ers = ERS(simulator.router, settings)
    targets = plan_grid(snap, settings)
    policy = GROUPS[group][0]
    metrics = EpisodeMetrics(settings.scheduling)
    flight = FlightStats(settings, simulator.region.centers, simulator.region.radius_m)
    readings = Readings(settings)
    for slot in range(STEPS):
        assert snap.slot == slot, (slot, snap.slot)
        before = replace(snap, uav_positions=snap.uav_positions.copy(), ue_positions=snap.ue_positions.copy())
        pairing.compare(before, simulator.region.centers, settings)
        readings.begin(before, runtime, targets)
        placements = policy(snap, ers)
        actions = fly_to(snap, targets, settings)
        result, snap = simulator.step(actions, placements)
        assert result.done == (slot == STEPS - 1) == (snap is None), (slot, result.done)
        metrics.add(before, result, placements)
        flight.add(before, actions, simulator.uav.positions)
        for record in runtime.completed + runtime.expired:
            readings.record(record, runtime)
        if (slot + 1) % 50 == 0:
            print(f"episode={episode} group={group} steps={slot+1} offers={metrics.offers} active={result.active_dags}")
    for record in runtime.dag_runtimes.values():
        readings.record(record, runtime)
    readings.verify(runtime, metrics)
    write_json(directory / f"group{group}-ep{episode}.json",
               dict(group=group, episode=episode, grid_start_s=readings.arrived, targets=targets.tolist(),
                    steps=readings.steps, dags=list(readings.records.values())))
    readings.records.clear()
    readings.steps.clear()
    readings.covered.clear()
    return metrics, flight, readings


def differences(rows, pooled):
    """先在同一回合计算百分点差，另列合并分母后的差值。"""
    def contrasts(rates):
        changes = {f"{i}-{j}": 100 * (rates[i] - rates[j])
                   for i, j in [(2, 1), (3, 2), (4, 3), (6, 5), (5, 3), (6, 4)]}
        changes["(6-4)-(5-3)"] = changes["6-4"] - changes["5-3"]
        return changes

    merged = contrasts({g: pooled[g]["on_time_rate"] for g in GROUPS})
    paired = [contrasts({g: rows[g, ep]["on_time_rate"] for g in GROUPS}) for ep in EPISODES]
    output = {}
    for label, pooled_pp in merged.items():
        values = np.array([row[label] for row in paired])
        output[label] = dict(episode_pp=values.tolist(), mean_pp=float(values.mean()),
                             std_pp=float(values.std(ddof=0)), ddof=0, pooled_pp=pooled_pp,
                             positive=int((values > 1e-12).sum()), negative=int((values < -1e-12).sum()),
                             tied=int((abs(values) <= 1e-12).sum()))
    return output


def run_batch(configs, output):
    """按回合依次执行六组，全部对账通过后汇总并画共用网格轨迹的分段图。"""
    seed = output / "seed1"
    details = seed / "details"
    details.mkdir(parents=True)
    (output / "config").mkdir()
    for g, settings in configs.items():
        write_json(output / "config" / f"group{g}.json",
                   dict(group=g, flight="grid", policy=GROUPS[g][0].__name__, seed=1, episodes=list(EPISODES),
                        environment={key: asdict(value) for key, value in settings._asdict().items()}))
    write_json(output / "config" / "definitions.json", {
        "cpu": "忙时从开算到完成、取消或截断。UE 汇总全部设备，利用率和平均积压按设备数归一。",
        "non_entry": "非入口从 DAG 到达到前驱全部就绪，未就绪计至取消或截断。就绪后等 CPU 至开算、取消或截断。",
        "links": "逐跳入队到首次发送前算排队，首次发送后未活动算暂停。未进入下一跳队列不计该跳。",
        "backlog": "每个步首、接纳当步新任务之前采样。无法选路单列发送端，空方向为零。",
        "active": "按事件间持续时间加权，分母含空闲。并行等待会重叠，不可相加作 DAG 时延。",
        "energy": "逐局记录五项总量，跨回合取回合均值。其余时间、周期及比特量按总量汇总。",
        "deployed": "按到达时刻 T ≤ t < 196 秒归属，T 为五机均到位的首个步首。",
        "comparison": "同一回合先相减，单位百分点，标准差 ddof=0。轻档同时改变均值和范围，带宽会改变决策。"
    })
    items = defaultdict(list)
    rows = {}
    with (seed / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        for episode in EPISODES:
            pairing = Pairing()
            for group, settings in configs.items():
                print(f"start episode={episode} group={group} policy={GROUPS[group][0].__name__}")
                started = perf_counter()
                item = run_episode(settings, group, episode, pairing, details)
                report = report_group([item])
                row = dict(kind="calibration", seed=1, episode=episode, group=group,
                           elapsed_s=perf_counter() - started, paired_to=1, **report)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                items[group].append(item)
                rows[group, episode] = row
                print(f"done episode={episode} group={group} elapsed={row['elapsed_s']:.3f}s "
                      f"finished={len(rows)}/60 steps={len(rows)*STEPS} T={item[2].arrived}")
            print(f"paired episode={episode} groups=1..6 frames={len(pairing.frames)}")
    assert set(rows) == {(g, ep) for g in GROUPS for ep in EPISODES}, list(rows)
    assert sum(row["env_steps"] for row in rows.values()) == 12000, len(rows)
    pooled = {g: report_group(items[g]) for g in GROUPS}
    assert all(pooled[g]["grid_start_s"] == pooled[1]["grid_start_s"] for g in GROUPS), pooled
    pairs = differences(rows, pooled)
    write_json(output / "pairs.json", dict(episodes=list(EPISODES), contrasts=pairs))
    write_json(output / "summary.json", dict(name=output.name, seed=1, episodes=list(EPISODES),
               env_steps=12000, completed_episodes=60, pairing_passed=True, policies=pooled, contrasts=pairs))
    print("validated episodes=60 env_steps=12000 summary.json pairs.json")
    figures = output / "figures" / "summary"
    subprocess.run([sys.executable, "-B", str(ROOT / "experiments_v2/runs/plot.py"),
                    "--segments", str(output / "summary.json"), "--output", str(figures)], check=True)
    plot = json.loads((figures / "plot_summary.json").read_text(encoding="utf-8"))
    assert plot["segments"] == [str(output / "summary.json")] and (figures / "segments.png").stat().st_size > 0
    print("complete grid segments.png")


def check_rules(configs):
    """用确定的单节点估时验证积压初值、共享、快照只读及固定分配。"""
    from unittest.mock import patch
    from methods_v2.baselines import policies

    assert set(configs) == set(range(1, 7)) and len(set(GROUPS.values())) == 6
    for group, settings in configs.items():
        local = settings.dag.min_cycles / settings.user.cpu_frequency_hz
        assert local > settings.scheduling.max_deadline_s == 5., (group, local)
        assert settings.channel.min_received_power_dbm == -86 and settings.scheduling.episode_slots == STEPS
        print(group, GROUPS[group][0].__name__, settings.dag.min_cycles, settings.dag.max_cycles,
              settings.channel.total_bandwidth_hz, "min_local_s", local)
    settings = configs[3]
    router = Router(ChannelModel(settings.channel), settings.user.transmit_power_w, settings.uav.transmit_power_w)
    ers = ERS(router, settings)
    dag = DAG(0, 0, 80., 1, [], np.array([3e5]), np.array([4e5]), np.array([1e8]), np.array([0]), 84.)
    snap = Snapshot(80, np.array([[0., 0., 100.], [500., 0., 100.]]), np.zeros((1, 3)),
                    [dag], np.array([0]), np.array([[True, False]]), np.eye(2, dtype=bool),
                    {0: (None, 0)}, np.zeros(1), np.zeros(2), np.zeros(1), np.zeros(2))
    for uav, ue, expected in [(0., 0., 0), (1., 0., None), (1., 2., 0)]:
        snap.uav_cpu_backlog_s[0] = uav
        snap.ue_cpu_backlog_s[0] = ue
        def inspect_tables(frame, estimator, tables):
            assert tables[0][0] is tables[1][0] and tables[0][1] is tables[1][1]
            np.testing.assert_equal(tables[0][0], [initial_uav, 0.])
            np.testing.assert_equal(tables[0][1], [initial_ue])
            return original(frame, estimator, tables)

        original = policies._choose_heft
        with patch.object(policies, "_choose_heft", inspect_tables):
            initial_uav = initial_ue = 0.
            plain = choose_heft(snap, ers)
            initial_uav, initial_ue = uav, ue
            loaded = choose_backlog(snap, ers)
        assert plain == [((0, 0), 0)] and loaded == [((0, 0), expected)], (plain, loaded)
        np.testing.assert_equal(snap.uav_cpu_backlog_s, [uav, 0.])
        np.testing.assert_equal(snap.ue_cpu_backlog_s, [ue])
        print(f"backlog=({uav},{ue}) plain={plain} loaded={loaded} shared=True unchanged=True")
    fixed = replace(dag, num_tasks=8, cpu_cycles=np.full(8, 1e8), output_bits=np.full(8, 4e5),
                    input_bits=np.full(8, 3e5), levels=np.zeros(8, int))
    frame = replace(snap, new_dags=[fixed], candidates={0: (None, 0, 1)},
                    uav_positions=np.array([[0., 0., 100.], [150., 0., 100.]]))
    selected = dict(choose_fixed(frame, ers))
    assert [selected[0, i] for i in range(8)] == [0, 1, 0, None, 0, 1, 0, None], selected
    print("fixed", selected)
    # 同一 UE 的三条手工入口，分别在上传中到期、完成交付、计算中截断。
    runtime = MeteredRuntime(settings, router, snap.ue_positions, snap.uav_positions)
    sample = [replace(dag, id=i, arrival_time_s=0., deadline_time_s=deadline,
                      cpu_cycles=np.array([cycles])) for i, (deadline, cycles) in
              enumerate([(.0001, 1e8), (4., 1e8), (201., 1.1e12)])]
    runtime.admit([(d, 0) for d in sample], [((d.id, 0), 0) for d in sample])
    runtime.advance(200.)
    readings = Readings(settings)
    readings.covered.update([0, 1, 2])
    for record in runtime.completed + runtime.expired + list(runtime.dag_runtimes.values()):
        readings.record(record, runtime)
    assert [readings.records[i]["status"] for i in range(3)] == ["timed_out", "completed", "pending"]
    assert math.isclose(readings.totals["completed"], 1e8) and readings.totals["pending"] > 0
    assert readings.links["ground_to_air"]["queue_s"] > 0 and readings.links["air_to_ground"]["sent_bits"] == 4e5
    metrics = EpisodeMetrics(settings.scheduling)
    metrics.offers = metrics.covered_offers = 3
    metrics.completed = metrics.covered_completed = metrics.timed_out = metrics.covered_timed_out = 1
    metrics.energy["compute_energy_j"] = runtime.compute_energy_j
    readings.verify(runtime, metrics)
    print("synthetic", json.dumps(readings.records), "active_s", dict(runtime.hop_seconds))
    print("checks passed")


def main():
    """检查手工初值或启动已定义的完整六组。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    print("python", sys.executable, "root", ROOT)
    for module in (Simulator, EventRuntime, choose_backlog, EpisodeMetrics, ERS):
        path = Path(sys.modules[module.__module__].__file__).resolve()
        assert path.is_relative_to(ROOT), path
        print("import", path)
    base = load_settings(ROOT / "config")
    configs = {group: group_settings(base, group) for group in GROUPS}
    if args.check:
        check_rules(configs)
    else:
        run_batch(configs, args.output.resolve())


if __name__ == "__main__":
    main()

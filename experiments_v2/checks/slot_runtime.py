"""用固定位置和 DAG 核对跨时隙的通信、计算与截止事件。"""

from contextlib import redirect_stdout
from dataclasses import replace
import math
from math import isclose
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.communication.channel_model import ChannelModel, LinkType
from environment_v2.communication.routing import Hop, Router
from environment_v2.runtime.event_runtime import EventRuntime
from environment_v2.settings import load_settings
from environment_v2.types import DAGStatus, TaskStatus, TransferStatus
from environment_v2.workload.dag_generator import DAG
from methods_v2.ers import sort_placements


class FixedChannel(ChannelModel):
    """使用便于手算的速率，保留真实位置可达判断和资源分配。"""

    def rate_bps(self, channel_gain, power_w, bandwidth_hz):
        """满带宽、1 W 时为 240 bit/s，按实际带宽和功率线性缩放。"""
        return 240.0 * (bandwidth_hz / self.config.total_bandwidth_hz) * power_w


class TraceRuntime(EventRuntime):
    """在检查入口记录事件、方向和通信份额。"""

    def __init__(self, *args):
        super().__init__(*args)
        self.shares = []
        self.remaining = {}
        self.starts = []

    def _tag(self, job):
        binding = self._bindings[job.transfer_id]
        side, sender = job.hop.sender_key
        target = "UE" if job.hop.link_type == LinkType.AIR_TO_GROUND else "UAV"
        return f"#{job.transfer_id} DAG{binding.record.dag_id}/{binding.record.node} {binding.record.purpose} {side.upper()}{sender}→{target}{job.hop.receiver}"

    def _enqueue_transfer(self, job):
        super()._enqueue_transfer(job)
        print(f"{self.now:.9f}s 入队 {self._tag(job)} {job.remaining_bits:.9f} bit")

    def _handle_transfer_finish(self, transfer_id):
        binding = self._bindings[transfer_id]
        print(f"{self.now:.9f}s 传完 {self._tag(binding.job)}")
        super()._handle_transfer_finish(transfer_id)

    def _handle_compute_finish(self, server_key):
        print(f"{self.now:.9f}s 算完 {self.servers[server_key].running.task_key} {server_key}")
        super()._handle_compute_finish(server_key)

    def _finish_sink(self, dag_id):
        super()._finish_sink(dag_id)
        if dag_id not in self.dag_runtimes:
            print(f"{self.now:.9f}s 按时 DAG {dag_id}")

    def _cancel(self, deadlines):
        for dag_id in deadlines:
            if dag_id in self.dag_runtimes:
                dag = self.dag_runtimes[dag_id]
                states = [(task.key, task.status.value) for task in dag.tasks.values()]
                links = [(self._tag(job), job.status.value, job.remaining_bits)
                         for record in dag.transfers for job in record.jobs
                         if job.status != TransferStatus.FINISHED]
                waiting = [(r.data, r.target) for r in self._waiting_routes if r.dag_id == dag_id]
                print(f"{self.now:.9f}s 截止取消 DAG {dag_id}; 子任务 {states}; 链路 {links}; 等路 {waiting}")
        super()._cancel(deadlines)

    def _reallocate_transfers(self):
        super()._reallocate_transfers()
        shares = {hop: (job.bandwidth_hz, job.power_w, job.rate_bps)
                  for hop, job in self._active_transfers.items()}
        self.shares.append((self.now, shares))
        self.remaining[self.now] = {hop: job.remaining_bits for hop, job in self._active_transfers.items()}
        if shares:
            print(f"{self.now:.9f}s 重分 (Hz, W, bit/s):",
                  [(self._tag(job), shares[hop]) for hop, job in self._active_transfers.items()])

    def _dispatch(self):
        before = {key: server.running for key, server in self.servers.items()}
        super()._dispatch()
        for key, server in self.servers.items():
            if server.running is not None and server.running is not before[key]:
                assert server.running.task_key not in self.starts
                self.starts.append(server.running.task_key)
                print(f"{self.now:.9f}s 开算 {server.running.task_key} {key}, "
                      f"原定完成 {server.running.finish_time_s:.9f}s")


def make_runtime(settings, ue, uavs, *, start=0., returns=False, physical=False):
    """建立固定场景，按需要使用实际信道速率或手算速率。"""
    settings = settings._replace(scheduling=replace(settings.scheduling, result_return=returns))
    model = (ChannelModel if physical else FixedChannel)(settings.channel)
    router = Router(model, settings.user.transmit_power_w, settings.uav.transmit_power_w)
    return TraceRuntime(settings, router, np.array(ue, dtype=float), np.array(uavs, dtype=float), start)


def make_dag(dag_id, at, deadline, cycles, *, ue=0, edges=(), inputs=None, outputs=None):
    """构造固定计算量、输入和输出的 DAG。"""
    size = len(cycles)
    levels = np.zeros(size, dtype=int)
    for parent, child in edges:
        levels[child] = max(levels[child], levels[parent] + 1)
    return DAG(dag_id, ue, at, size, list(edges),
               np.zeros(size) if inputs is None else np.array(inputs, dtype=float),
               np.ones(size) if outputs is None else np.array(outputs, dtype=float),
               np.array(cycles, dtype=float), levels, deadline)


def step(runtime, end, *, ue=None, uavs=None):
    """先结清当前边界，再刷新固定位置。"""
    runtime.advance(end)
    print(f"{end:.9f}s 增量 J 计算/UE/普通/回传 {runtime.compute_energy_j:.9f} "
          f"{runtime.ue_tx_energy_j:.9f} {runtime.tx_energy_j:.9f} {runtime.return_energy_j:.9f}")
    runtime.refresh_positions(
        runtime.ue_positions if ue is None else np.array(ue, dtype=float),
        runtime.uav_positions if uavs is None else np.array(uavs, dtype=float),
    )


def assert_empty(runtime):
    """核对 DAG、队列、在途数据及事件全部清空。"""
    assert not (runtime.dag_runtimes or runtime.tasks or runtime._bindings
                or runtime._active_transfers or runtime.channels or runtime._waiting_routes
                or runtime._ready_for_server or runtime._events)
    assert all(server.running is None and not server.queued for server in runtime.servers.values())


def free_gain(distance):
    """按波长独立计算纯自由空间增益。"""
    return (299792458 / 5e9 / (4 * math.pi * max(distance, 1e-6))) ** 2


def expected_gain(horizontal, *, air=False):
    """用波长和线性功率比独立计算固定高度样例。"""
    distance = max(horizontal, 1e-6) if air else math.hypot(100, horizontal)
    free = free_gain(distance)
    if air:
        return free * 10 ** (-1.2 / 10)
    angle = math.degrees(math.atan2(100, horizontal))
    probability = 1 / (1 + 9.61 * math.exp(.16 * (9.61 - angle)))
    return free / 10 ** ((23 - 21.8 * probability) / 10)


def expected_rate(gain, power, bandwidth):
    """由接收功率和带内噪声独立计算 bit/s。"""
    return bandwidth * math.log1p(gain * power / (10 ** -20.4 * bandwidth)) / math.log(2)


def event_settings(settings):
    """保留手算事件样例所需的 1 W、双向 −83 dBm 和定距拓扑。"""
    return settings._replace(uav=replace(settings.uav, transmit_power_w=1.),
                             channel=replace(settings.channel, min_received_power_dbm=-83., air_range_m=400.))


def check_channel(settings):
    """核对临界点两侧、空空端点及附加损耗退化。"""
    print("\n[物理信道]")
    model = ChannelModel(settings.channel)
    router = Router(model, settings.user.transmit_power_w, settings.uav.transmit_power_w)
    ue, uav = np.array([0., 0., 0.]), np.array([0., 0., 100.])
    point = np.array([200., 0., 100.])
    up, down, air = LinkType.GROUND_TO_AIR, LinkType.AIR_TO_GROUND, LinkType.AIR_TO_AIR
    gain = model.average_channel_gain(ue, point, up)
    assert isclose(gain, expected_gain(200)) and gain == model.average_channel_gain(point, ue, down)
    received = 10 * math.log10(1000 * model.received_power_w(ue, point, .1, up))
    assert abs(received + 83.105) < .001
    print(f"上行 200m G={gain:.12g} 接收={received:.9f} dBm")
    free = ChannelModel(replace(settings.channel, los_loss_db=0., nlos_loss_db=0.))
    for source, dest, kind in [(ue, point, up), (point, ue, down)]:
        actual = free.average_channel_gain(source, dest, kind)
        assert isclose(actual, free_gain(math.hypot(200, 100)))
    print(f"附加损耗为零 双向 G={actual:.12g}")
    assert settings.user.transmit_power_w == settings.uav.transmit_power_w == .1
    assert settings.channel.air_range_m is None and settings.channel.min_received_power_dbm == -80
    # 独立用自由空间损耗反解空空边界，用平均增益查找地空边界。
    radius = 299792458 / (4 * math.pi * 5e9) * 10 ** ((20 + 80 - 1.2) / 20)
    lo, hi = 0., 800.
    for _ in range(50):
        x = (lo + hi) / 2
        if .1 * expected_gain(x) >= 1e-11:
            lo = x
        else:
            hi = x
    for offset in (-.0001, .0001):
        other = uav + [radius + offset, 0, 0]
        point = uav + [lo + offset, 0, 0]
        assert router.can_upload(ue, point) == (offset < 0)
        assert router.can_download(point, ue) == (offset < 0)
        assert router.in_air_range(uav, other) == (offset < 0)
    assert router.in_air_range(uav, uav + [415.5, 0, 0])
    assert not router.in_air_range(uav, uav + [415.6, 0, 0])
    print("功率门限地空水平/空空距离(m)", lo, radius, "两侧±0.0001 m 通过")
    for limit in (300., 400., 425.):
        router = Router(ChannelModel(replace(settings.channel, air_range_m=limit)), .1, 1.)
        assert router.in_air_range(uav, uav + [limit, 0, 0])
        assert not router.in_air_range(uav, uav + [limit + .001, 0, 0])
        assert not router.in_air_range(uav, uav + [limit, 0, 1])
        print("空空端点/超出 0.001m", limit, True, False)
    for distance in (0., 300., 300.001, 400., 425.):
        other = uav + [distance, 0, 0]
        gain = model.average_channel_gain(uav, other, air)
        assert isclose(gain, expected_gain(distance, air=True))
        baseline = free.average_channel_gain(uav, other, air)
        assert isclose(baseline, free_gain(distance))
        assert isclose(gain / baseline, 10 ** (-1.2 / 10))
        power = 10 * math.log10(1000 * gain)
        if distance == 300:
            assert abs(power + 67.170) < .001
        rate = model.rate_bps(gain, 1., 20e6)
        theory = expected_rate(expected_gain(distance, air=True), 1., 20e6)
        assert isclose(rate, theory)
        print(f"空空 {distance}m {power:.9f} dBm 实测/理论/自由空间 Mbit/s "
              f"{rate/1e6:.6f} {theory/1e6:.6f} {expected_rate(baseline, 1., 20e6)/1e6:.6f}")
    for threshold, radii in [(-83, (199.2, 301.4)), (-86, (223.5, 354.3)), (-84, (207., 317.1)), (-77, (154.4, 232.4)), (-76, (None, None))]:
        channel = ChannelModel(replace(settings.channel, min_received_power_dbm=threshold))
        router = Router(channel, .1, 1.)
        for power, radius in zip((.1, 1.), radii):
            low, high = 0., 600.
            for _ in range(50):
                mid = (low + high) / 2
                if 10 * math.log10(1000 * power * expected_gain(mid)) >= threshold:
                    low = mid
                else:
                    high = mid
            if radius is not None:
                assert abs(low - radius) < .051
            flags = []
            for x in (low - .0001, low + .0001):
                point = uav + [x, 0, 0]
                flags.append(router.can_upload(ue, point) if power == .1 else router.can_download(point, ue))
            assert flags == [True, False]
            print(f"{threshold} dBm {power} W 临界水平距离 {low:.9f} m ±0.0001m {flags}")


def check_air(settings):
    """用真实跨机前驱传输核对独占参考时长。"""
    runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100], [300, 0, 100]], physical=True)
    dag = make_dag(7, 0., 5., [1e8, 1e8], edges=[(0, 1)], inputs=[1e6, 0], outputs=[2e6, 1.])
    record = runtime.admit([(dag, 0)], [((7, 0), 0), ((7, 1), 1)])[7]
    runtime.advance(1.)
    job, = record.tasks[1].predecessor_records[7, 0].jobs
    assert job.hop == Hop(0, 1, LinkType.AIR_TO_AIR)
    ref = runtime.router.transfer_duration_s(job.hop, 2e6, runtime.ue_positions, runtime.uav_positions)
    actual = job.finish_time_s - job.start_time_s
    assert isclose(actual, ref) and isclose(ref, 2e6 / expected_rate(expected_gain(300, air=True), .1, 20e6))
    print("机间 300m 2Mbit 独占参考/实际 s", ref, actual)


def check_sharing(settings, distance):
    """真实信道下，四跳中空空先完成，其余三跳按剩余比特重分。"""
    print("\n[四跳到三跳]")
    users = [[0, 0, 0], [50, 0, 0], [100, 0, 0]]
    uavs = [[500, 0, 100], [0, 0, 100], [75, 0, 100]]
    runtime = make_runtime(settings, users, uavs, physical=True)
    gains = [expected_gain(75, air=True), expected_gain(distance), expected_gain(50), expected_gain(100)]
    total = settings.uav.transmit_power_w
    powers = [total / 2, total / 2, .1, .1]
    rates = [expected_rate(g, p, 5e6) for g, p in zip(gains, powers)]
    payload = .15 * rates[0]
    initial = .25 * expected_rate(expected_gain(0), .1, 20e6)
    dag = make_dag(30, 0., 5., [3.75e9, 1e9, 1e8], edges=[(0, 1), (0, 2)],
                   inputs=[initial, 0., 0.], outputs=[payload, 1., 1.])
    record = runtime.admit([(dag, 1)], [((30, 0), 1), ((30, 1), 2), ((30, 2), None)])[30]
    step(runtime, 1., ue=[[distance, 0, 0], *users[1:]])
    uploads = [make_dag(i + 30, 1., 6., [1e8], ue=i, inputs=[2e8]) for i in (1, 2)]
    others = runtime.admit([(d, 1) for d in uploads], [((d.id, 0), 1) for d in uploads])
    jobs = [record.tasks[i].predecessor_records[30, 0].jobs[0] for i in (1, 2)]
    jobs.extend(d.tasks[0].input_record.jobs[0] for d in others.values())
    ref = runtime.router.transfer_duration_s(jobs[1].hop, payload, runtime.ue_positions, runtime.uav_positions)
    assert isclose(ref, payload / expected_rate(gains[1], total, 20e6))
    runtime.advance(1.2)
    first = jobs[0]
    assert isclose(first.finish_time_s, 1.15) and isclose(first.tx_energy_j, .15 * total / 2)
    shares = dict(runtime.shares)[1.]
    assert len(shares) == 4 and len(runtime._active_transfers) == 3
    for job, power, rate in zip(jobs, powers, rates):
        np.testing.assert_allclose(shares[job.hop], (5e6, power, rate), rtol=1e-10)
    dbm = 10 * math.log10(1000 * powers[1] * jobs[1].channel_gain)
    assert dbm < settings.channel.min_received_power_dbm < dbm + 10 * math.log10(2)
    print(f"下行 {distance}m 分配后 {dbm:.9f} dBm，独占估时 {ref:.9f}s")
    for i, power in enumerate((total, .1, .1), 1):
        job = jobs[i]
        rate = expected_rate(gains[i], power, 20e6 / 3)
        left = job.payload_bits - rates[i] * .15
        np.testing.assert_allclose(
            [job.bandwidth_hz, job.power_w, job.rate_bps, job.remaining_bits,
             job.predicted_finish_s, job.tx_energy_j],
            [20e6 / 3, power, rate, left - rate * .05, 1.15 + left / rate, powers[i] * .15 + power * .05],
            rtol=1e-10,
        )
        print(f"{job.hop} 1.15s 余 {runtime.remaining[first.finish_time_s][job.hop]:.6f} bit，"
              f"1.2s 余 {job.remaining_bits:.6f} bit，预计完成 {job.predicted_finish_s:.9f}s")
        assert isclose(runtime.remaining[first.finish_time_s][job.hop], left)
    np.testing.assert_allclose([runtime.ue_tx_energy_j, runtime.tx_energy_j, runtime.return_energy_j],
                               [.04, .2 * total, 0.])


def check_energy(settings):
    """核对两端分账、入口与回传中继、截断和取消。"""
    print("\n[发射分账]")
    for relay in (False, True):
        runtime = make_runtime(settings, [[0, 0, 0]], [[150, 0, 100], [400, 0, 100]], returns=True)
        dag = make_dag(40, 0., 5., [.25 * 5e9], inputs=[9.6], outputs=[24.])
        record = runtime.admit([(dag, 0)], [((40, 0), int(relay))])[40]
        step(runtime, .25)
        assert isclose(runtime.ue_tx_energy_j, .025)
        step(runtime, 1.)
        assert record.status == DAGStatus.COMPLETED
        expected = [.04, .04 if relay else 0., .2 if relay else .1]
        amounts = [record.ue_tx_energy_j, record.tx_energy_j, record.return_energy_j]
        np.testing.assert_allclose(amounts, expected)
        np.testing.assert_allclose([.025 + runtime.ue_tx_energy_j, runtime.tx_energy_j,
                                    runtime.return_energy_j], expected)
        print(f"中继={relay} UE/普通/回传 J {amounts} 合计 {sum(amounts):.9f}")
    runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100]], start=199.)
    dags = [make_dag(i, 199., deadline, [1e8], inputs=[48.]) for i, deadline in [(41, 199.25), (42, 204.)]]
    records = runtime.admit([(d, 0) for d in dags], [((d.id, 0), 0) for d in dags])
    step(runtime, 200.)
    assert records[41].status == DAGStatus.TIMED_OUT and records[42].status == DAGStatus.ACTIVE
    np.testing.assert_allclose([records[41].ue_tx_energy_j, records[42].ue_tx_energy_j,
                                runtime.ue_tx_energy_j, runtime.tx_energy_j], [.025, .075, .1, 0.])
    print("取消/未决 UE J", records[41].ue_tx_energy_j, records[42].ue_tx_energy_j)


def check_resume(settings):
    """用 100 bit 核对跨步进度、断链、带宽功率和发送能耗。"""
    print("\n[续传、断链、分步发送能耗]")
    uavs = [[150, 0, 100], [0, 0, 100], [100, 0, 100], [0, 100, 100]]
    broken = [*uavs[:2], [401, 0, 100], uavs[3]]
    runtime = make_runtime(settings, [[0, 0, 0]], uavs)
    freq = settings.uav.cpu_frequency_hz
    dag = make_dag(1, 0., 5., np.array([.75, .125, .125]) * freq,
                   edges=[(0, 1), (0, 2)], inputs=[6., 0., 0.], outputs=[100., 1., 1.])
    record = runtime.admit([(dag, 1)], [((1, 0), 1), ((1, 1), 2), ((1, 2), 3)])[1]
    step(runtime, 1.)
    next_ = record.tasks[1].predecessor_records[1, 0].jobs[0]
    other = record.tasks[2].predecessor_records[1, 0].jobs[0]
    step(runtime, 2., uavs=broken)
    before = next_.remaining_bits
    first_energy = runtime.tx_energy_j
    assert next_.status == TransferStatus.PAUSED
    assert next_.bandwidth_hz == next_.power_w == 0
    assert runtime.get_backlogs()[3][1] == 80.
    step(runtime, 3., uavs=uavs)
    paused = next_.remaining_bits
    paused_energy = runtime.tx_energy_j
    assert next_.tx_energy_j == .5
    step(runtime, 3.125)
    resumed = next_.remaining_bits
    third_energy = runtime.tx_energy_j
    step(runtime, 4.)
    assert before == paused == 40. and resumed == 10.
    assert isclose(next_.finish_time_s, 3. + 1 / 6)
    assert isclose(other.finish_time_s, 2. + 1 / 6)
    shares = dict(runtime.shares)
    assert shares[1.][other.hop][:2] == (10e6, .5)
    assert shares[2.][other.hop][:2] == (20e6, 1.)
    assert first_energy == 1. and isclose(paused_energy, 1 / 6)
    assert isclose(third_energy + runtime.tx_energy_j, 1 / 6)
    print(f"UAV1→UAV2 已传 {100-before:g} bit，边界/暂停后/恢复 0.125s 后剩余 "
          f"{before:g}/{paused:g}/{resumed:g} bit，完成 {next_.finish_time_s:.9f}s")
    print(f"UAV1→UAV2 各段功率×时长=.5W×1s + 0W×1s + 1W×1/6s，累计 {next_.tx_energy_j:.9f} J")
    print(f"团队传输 J，时隙 [1,2]/[2,3]/[3,4]："
          f"{first_energy:.9f}/{paused_energy:.9f}/{third_energy + runtime.tx_energy_j:.9f}")
    step(runtime, 5.)
    assert_empty(runtime)


def check_reallocation(settings):
    """用实际信道核对 10.3 秒完成后当场重分。"""
    print("\n[实际信道步内重分]")
    runtime = make_runtime(settings, [[0, 0, 0]],
                           [[0, 0, 100], [75, 0, 100], [175, 0, 100]],
                           start=9., physical=True)
    other = Hop(0, 2, LinkType.AIR_TO_AIR)
    uplink_bits = .25 * expected_rate(expected_gain(0), .1, 20e6)
    payload = .3 * expected_rate(expected_gain(75, air=True), .5, 10e6)
    freq = settings.uav.cpu_frequency_hz
    dag = make_dag(2, 9., 14., np.array([.75, .125, .125]) * freq,
                   edges=[(0, 1), (0, 2)], inputs=[uplink_bits, 0., 0.], outputs=[payload, 1., 1.])
    record = runtime.admit([(dag, 0)], [((2, 0), 0), ((2, 1), 1), ((2, 2), 2)])[2]
    step(runtime, 10.)
    step(runtime, 11.)
    finished = record.tasks[1].predecessor_records[2, 0].jobs[0]
    after = next(shares for at, shares in runtime.shares if at == finished.finish_time_s)
    assert isclose(finished.finish_time_s, 10.3)
    assert dict(runtime.shares)[10.][other][:2] == (10e6, .5)
    assert after[other][:2] == (20e6, 1.)
    for bandwidth, power, rate in (dict(runtime.shares)[10.][other], after[other]):
        assert isclose(rate, expected_rate(expected_gain(175, air=True), power, bandwidth))
    print(f"UAV0→UAV1 载荷 {payload:.9f} bit，结束 {finished.finish_time_s:.9f}s；"
          f"UAV0→UAV2 份额 {dict(runtime.shares)[10.][other]} → {after[other]} (Hz, W, bit/s)")


def check_routes(settings):
    """核对旧 DAG 的边界选路、固定中继、等路恢复和过期。"""
    initial = [[150, 0, 100], [0, 0, 100], [220, 0, 100]]
    relay = [*initial[:2], [500, 0, 100]]
    no_route = [*initial[:2], [560, 0, 100]]
    for dag_id, (case, current, deadline) in enumerate([
        ("直连", initial, 5.), ("中继第二跳暂停", relay, 5.),
        ("留源后恢复", no_route, 5.), ("留源后到期", no_route, 1.5),
    ], 3):
        print(f"\n[路由 {case}]")
        runtime = make_runtime(settings, [[120, 0, 0]], initial)
        assert runtime.router.nearest_uav(runtime.ue_positions[0], runtime.uav_positions) == 0
        freq = settings.uav.cpu_frequency_hz
        dag = make_dag(dag_id, 0., deadline, [.75 * freq, .125 * freq],
                       edges=[(0, 1)], inputs=[6., 0.], outputs=[180., 1.])
        record = runtime.admit([(dag, 0)], [((dag_id, 0), 1), ((dag_id, 1), 2)])[dag_id]
        # 直连时管理机切到 1，中继时保持 0，失联时两条路径都不可达。
        x = 0 if case == "直连" else 120
        step(runtime, 1., ue=[[x, 0, 0]], uavs=current)
        assert record.tasks[0].finish_time_s == 1.
        assert record.access_uav == (1 if x == 0 else 0)
        result = record.tasks[1].predecessor_records[dag_id, 0]
        path = [(job.hop.sender, job.hop.receiver) for job in result.jobs]
        print(f"1s DAG {dag_id}：到达管理 UAV0，当前最近 UAV{record.access_uav}，路径 {path}，"
              f"UAV 发送积压 {runtime.get_backlogs()[3].tolist()} bit")
        if case == "直连":
            assert path == [(1, 2)]
            step(runtime, 2.)
            assert result.finish_time_s == 1.75
        elif case == "中继第二跳暂停":
            assert path == [(1, 0), (0, 2)]
            step(runtime, 2., uavs=no_route)
            first, second = result.jobs
            assert first.finish_time_s == 1.75 and second.status == TransferStatus.PAUSED
            assert second.remaining_bits == 120. and runtime.get_backlogs()[3][0] == 120.
            step(runtime, 3., uavs=relay)
            assert second.remaining_bits == 120. and runtime.tx_energy_j == 0.
            step(runtime, 4.)
            assert result.finish_time_s == 3.5
            print(f"首跳 UAV1→UAV0 到达 {first.finish_time_s}s；"
                  f"次跳 UAV0→UAV2 在 [2,3] 暂停，余 120 bit，{result.finish_time_s}s 送达")
        else:
            assert not path and runtime.get_backlogs()[3][1] == 180.
            step(runtime, 2., uavs=initial)
            if case == "留源后恢复":
                job, = result.jobs
                assert job.source_ready_s == 2.
                step(runtime, 3.)
                assert len(result.jobs) == 1 and result.finish_time_s == 2.75
                print(f"只入队一次，UAV1→UAV2，队列入队 {job.source_ready_s}s、送达 {result.finish_time_s}s")
            else:
                assert runtime.expired == [record] and record.settled_time_s == 1.5
                assert not result.jobs and runtime.get_backlogs()[3][1] == 0.
                assert_empty(runtime)


def check_queues(settings):
    """核对已有链路队头、旧数据和 ERS 新入口，以及 CPU 按输入到齐排队。"""
    print("\n[链路 FIFO 与 ERS]")
    near, far = [[0, 0, 100]], [[600, 600, 100]]
    runtime = make_runtime(settings, [[0, 0, 0]], near)
    ue_freq = settings.user.cpu_frequency_hz
    dag_a = make_dag(10, 0., 5., [1e9], inputs=[60.])
    dag_b = make_dag(11, 0., 5., [1.25 * ue_freq, 1e9],
                     edges=[(0, 1)], outputs=[24., 1.])
    records = runtime.admit([(dag_a, 0), (dag_b, 0)], [((10, 0), 0), ((11, 0), None), ((11, 1), 0)])
    step(runtime, 1., uavs=far)
    step(runtime, 2., uavs=near)
    assert np.array_equal(runtime.get_backlogs()[2], [60.])
    new = make_dag(12, 2., 7., [1e9, 2e9], inputs=[3., 3.])
    placements = sort_placements([((12, 0), 0), ((12, 1), 0)], {(12, 0): 1., (12, 1): 2.})
    runtime.admit([(new, 0)], placements)
    head = records[10].tasks[0].input_record.jobs[0]
    channel = runtime.channels[head.hop]
    requests = [runtime._bindings[job.transfer_id].record for job in (channel.active, *channel.queued)]
    order = [runtime._consumers(runtime.dag_runtimes[r.dag_id], r)[0].key for r in requests]
    assert order == [(10, 0), (11, 1), (12, 1), (12, 0)]
    print(f"2s UE0→UAV0 队头剩 {head.remaining_bits:g} bit，实际队列 {order}")

    print("\n[CPU FIFO]")
    runtime = make_runtime(settings, [[0, 0, 0], [50, 0, 0]], near)
    old = make_dag(13, 0., 5., np.array([1.25, 1.25, .5, .25]) * ue_freq,
                   edges=[(0, 2), (2, 3)])
    records = runtime.admit([(old, 0)], [((13, node), None) for node in range(4)])
    step(runtime, 1.)
    new = make_dag(14, 1., 6., [.25 * ue_freq])
    records.update(runtime.admit([(new, 0)], [((14, 0), None)]))
    step(runtime, 4.)
    order = sorted((task.start_time_s, task.key) for dag in records.values() for task in dag.tasks.values())
    assert order == [(0., (13, 0)), (1.25, (13, 1)), (2.5, (14, 0)), (2.75, (13, 2)), (3.25, (13, 3))]
    print(f"UE0 实际开算顺序 (秒, 子任务) {order}")


def check_deadline(settings):
    """核对截止恰好回传、稍晚回传及刚算完时的结算顺序。"""
    print("\n[截止同刻与链路释放]")
    freq = settings.uav.cpu_frequency_hz
    for dag_id, payload, compute, expected in [
        (15, 240., .75, DAGStatus.COMPLETED),
        (16, 270., .75, DAGStatus.TIMED_OUT),
        (17, 240., 1.75, DAGStatus.TIMED_OUT),
    ]:
        runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100]], returns=True)
        dag = make_dag(dag_id, 0., 2., [compute * freq], inputs=[6.], outputs=[payload])
        record = runtime.admit([(dag, 0)], [((dag_id, 0), 0)])[dag_id]
        step(runtime, 1.)
        count_before = runtime.finished_tasks
        step(runtime, 2.)
        assert record.status == expected and record.settled_time_s == 2.
        assert count_before + runtime.finished_tasks == 1
        assert (len(runtime.completed), len(runtime.expired)) == (
            (1, 0) if expected == DAGStatus.COMPLETED else (0, 1)
        )
        assert record.finish_time_s == (2. if expected == DAGStatus.COMPLETED else None)
        assert runtime.finished_tasks == (1 if dag_id == 17 else 0)
        print(f"DAG {dag_id} 状态={record.status.value}，结算={record.settled_time_s}s，"
              f"实际完成={record.finish_time_s}，本步算完={runtime.finished_tasks}，"
              f"本步回传 {runtime.return_energy_j:g} J")
        assert_empty(runtime)

    runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100]], returns=True)
    a = make_dag(18, 0., 1.5, [.25 * freq], inputs=[6.], outputs=[720.])
    b = make_dag(19, 0., 5., [.25 * freq], inputs=[6.], outputs=[120.])
    records = runtime.admit([(a, 0), (b, 0)], [((18, 0), 0), ((19, 0), 0)])
    step(runtime, 1.)
    step(runtime, 2.)
    cancelled = records[18].tasks[0].return_record.jobs[0]
    following = records[19].tasks[0].return_record.jobs[0]
    assert cancelled.status == TransferStatus.CANCELLED and following.start_time_s == 1.5
    assert following.finish_time_s == 2.
    assert isclose(cancelled.tx_energy_j, 1.) and isclose(following.tx_energy_j, .5)
    print(f"DAG 18 回传取消后 DAG 19 的 UAV0→UE0 回传 {following.start_time_s}s 开始，"
          f"{following.finish_time_s}s 完成")


def check_cpu_energy(settings):
    """核对部分计算能耗、已排队任务取消和失效完成事件。"""
    print("\n[CPU 取消、分步能耗与失效事件]")
    runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100]])
    freq = settings.uav.cpu_frequency_hz
    kappa = settings.uav.kappa
    work = [(20, 5., 2.5), (21, 3.5, 1.), (22, 3.25, .5), (23, 5., .75)]
    dags = [make_dag(id_, 0., deadline, [seconds * freq], inputs=[6.])
            for id_, deadline, seconds in work]
    records = runtime.admit([(dag, 0) for dag in dags], [((dag.id, 0), 0) for dag in dags])
    step(runtime, 1.)
    step(runtime, 2.)
    assert isclose(runtime.get_backlogs()[1][0], 3.)
    step(runtime, 3.)
    task = records[21].tasks[0]
    first = task.compute_energy_j
    assert task.start_time_s == 2.75 and task.finish_time_s is None
    assert isclose(first, kappa * freq**3 * .25)
    next_before = records[23].tasks[0].compute_energy_j
    step(runtime, 4.)
    second = task.compute_energy_j - first
    assert isclose(second, kappa * freq**3 * .5) and runtime.finished_tasks == 0
    assert [dag.dag.id for dag in runtime.expired] == [22, 21]
    assert all(records[id_].tasks[0].status == TaskStatus.CANCELLED for id_ in (21, 22))
    assert records[22].tasks[0].start_time_s is None
    next_task = records[23].tasks[0]
    assert next_task.start_time_s == 3.5 and next_task.finish_time_s is None
    assert next_task.compute_energy_j > next_before
    assert runtime.servers["uav", 0].running.task_key == (23, 0)
    print(f"DAG21 子任务(21,0)，UAV0 f={freq:g} Hz、κ={kappa:g}，"
          f"预期 {kappa * freq**3 * .25:g}/{kappa * freq**3 * .5:g} J，"
          f"实测 {first:g}/{second:g} J；在 3.5s 取消，实际完成时刻=None")
    step(runtime, 5.)
    assert next_task.finish_time_s == 4.25
    print(f"DAG23 自 {next_task.start_time_s}s 算到 {next_task.finish_time_s}s，越过 DAG21 原定的 3.75s")
    assert_empty(runtime)


def check_shared(settings):
    """保留同一前驱到同一节点只传一份的检查。"""
    print("\n[共享前驱]")
    runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100]])
    dag = make_dag(24, 0., 5., [1e8] * 3, edges=[(0, 1), (0, 2)], outputs=[24., 1., 1.])
    record = runtime.admit([(dag, 0)], [((24, 0), None), ((24, 1), 0), ((24, 2), 0)])[24]
    step(runtime, 5.)
    shared = record.tasks[1].predecessor_records[24, 0]
    assert shared is record.tasks[2].predecessor_records[24, 0]
    assert isclose(record.ue_tx_energy_j, .1) and record.tx_energy_j == 0.
    assert sum(transfer is shared for transfer in record.transfers) == 1 and len(shared.jobs) == 1
    assert_empty(runtime)
    print("DAG24 的 (24,0) 向 UAV0 传 1 份供 (24,1) 和 (24,2) 共用")


def check_withdrawal(settings):
    """真实信道下等距两跳同发，改回源机后只留一条。"""
    print("\n[在传改派，真实信道]")
    runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100], [75, 0, 100], [0, 75, 100]],
                           physical=True)
    rate = expected_rate(expected_gain(75, air=True), .5, 10e6)
    initial = .25 * expected_rate(expected_gain(0), .1, 20e6)
    dag = make_dag(50, 0., 5., [3.75e9, 5e8, 5e8], edges=[(0, 1), (0, 2)],
                   inputs=[initial, 0, 0], outputs=[1.5 * rate, 1, 1])
    record = runtime.admit([(dag, 0)], [((50, i), i) for i in range(3)])[50]
    step(runtime, 1.)
    step(runtime, 2.)
    a, b = [record.tasks[i].predecessor_records[50, 0].jobs[0] for i in (1, 2)]

    def show(label):
        print(label, "活动跳", [j.transfer_id for j in runtime._active_transfers.values()],
              "完成事件", [(t, i) for t, _, k, i in runtime._events if k == "transfer_finish"])
        for job in (a, b):
            print(f"#{job.transfer_id} 0→{job.hop.receiver}", job.status.value,
                  "载荷/已发/剩余 bit", job.payload_bits, job.payload_bits - job.remaining_bits, job.remaining_bits,
                  "Hz/W/bit每秒/预计结束/已发秒/J", job.bandwidth_hz, job.power_w, job.rate_bps,
                  job.predicted_finish_s, job.sending_s, job.tx_energy_j)

    show("2s 改派前")
    for job in (a, b):
        np.testing.assert_allclose([job.remaining_bits, job.rate_bps, job.predicted_finish_s,
                                    job.bandwidth_hz, job.power_w, job.sending_s, job.tx_energy_j],
                                   [.5 * rate, rate, 2.5, 10e6, .5, 1., .5])
    runtime.admit([], [((50, 1), 0), ((50, 2), 2)])
    runtime.advance(2.)
    show("2s (50,1) 从 1 改到 0")
    assert a.status == TransferStatus.CANCELLED and a.cancelled_s == 2. and a.finish_time_s is None
    assert a.predicted_finish_s is None and a.power_w == a.bandwidth_hz == 0.
    assert [i for _, _, k, i in runtime._events if k == "transfer_finish"] == [b.transfer_id]
    assert record.tasks[1].start_time_s == 2. and record.tasks[2].start_time_s is None
    np.testing.assert_allclose([a.remaining_bits, b.remaining_bits, a.tx_energy_j, b.tx_energy_j,
                                b.bandwidth_hz, b.power_w, b.rate_bps, b.predicted_finish_s],
                               [.5 * rate, .5 * rate, .5, .5, 20e6, 1., 2 * rate, 2.25])
    step(runtime, 3.)
    assert record.status == DAGStatus.COMPLETED and a.finish_time_s is None
    assert set(record.holders["predecessor", 0]) == {0, 2}
    np.testing.assert_allclose([runtime.tx_energy_j, record.tx_energy_j, a.tx_energy_j,
                                b.tx_energy_j, b.finish_time_s, record.finish_time_s],
                               [.25, 1.25, .5, .75, 2.25, 2.35])
    print("越过原 2.5s 事件，取消跳未交付；普通发送本步/累计 J", runtime.tx_energy_j, record.tx_energy_j)


def check_reuse(settings):
    """验证同目标、不同目标共用一跳和中继本地使用。"""
    positions = [[100, 0, 100], [410, 0, 100], [430, 0, 100]]
    for relay in (False, True):
        print("\n[共享撤销] 中继", relay)
        runtime = make_runtime(settings, [[0, 0, 0]], positions)
        target = int(relay)
        dag = make_dag(51, 0., 5., [1e8] * 3, edges=[(0, 1), (0, 2)], outputs=[48., 1., 1.])
        record = runtime.admit([(dag, 0)], [((51, 0), None), ((51, 1), target), ((51, 2), target)])[51]
        step(runtime, 1.)
        left, right = record.tasks[1], record.tasks[2]
        shared = left.predecessor_records[51, 0]
        assert shared is right.predecessor_records[51, 0]
        job = shared.jobs[0]
        assert len(runtime._active_transfers) == 1 and job.remaining_bits == 36.
        print("1s 两后继同一请求", job.transfer_id, "已发/剩余/累计J", 12., job.remaining_bits, job.tx_energy_j)
        runtime.admit([], [((51, 1), 2 if relay else None), ((51, 2), target)])
        assert right.predecessor_records[51, 0].jobs[0] is job
        if relay:
            assert left.predecessor_records[51, 0].jobs[0] is job
        step(runtime, 2.)
        assert job.remaining_bits == 12. and job.sending_s == 1.5
        assert len(runtime._active_transfers) == 1 and isclose(record.ue_tx_energy_j, .15)
        print("2s 一方改派后原跳", job.transfer_id, "已发/剩余/累计J", 36., job.remaining_bits, record.ue_tx_energy_j)
        if relay:
            runtime.admit([], [((51, 2), 0), ((51, 1), 2)])
            assert shared.jobs[1].status == TransferStatus.CANCELLED
            assert shared.jobs[1].source_ready_s is None and shared.jobs[1].tx_energy_j == 0.
            assert right.predecessor_records[51, 0].jobs[0] is job
            step(runtime, 3.)
            assert record.status == DAGStatus.COMPLETED and right.start_time_s == job.finish_time_s == 2.5
            assert set(record.holders["predecessor", 0]) == {None, 0, 2}
            assert isclose(left.start_time_s, 2.7) and isclose(record.ue_tx_energy_j, .2)
            assert isclose(record.tx_energy_j, .2) and len(list(record.iter_hops())) == 3
            print("中继 0 收齐即开算，原次跳撤销，0→2 送达", left.start_time_s,
                  "UE/转发 J", record.ue_tx_energy_j, record.tx_energy_j)
        else:
            runtime.admit([], [((51, 2), None)])
            assert not runtime.channels and not record.requests and job.status == TransferStatus.CANCELLED
            step(runtime, 3.)
            assert job.remaining_bits == 12. and job.finish_time_s is None and runtime.ue_tx_energy_j == 0.
            assert record.status == DAGStatus.COMPLETED
            print("最后一方撤销", job.status.value, job.remaining_bits, "bit 未发，保留", record.ue_tx_energy_j, "J")


def check_stages(settings):
    """撤销排队、断链和待选路请求，部分输入不抵新目标。"""
    print("\n[排队、暂停、等路取消]")
    runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100], [100, 0, 100]])
    dag = make_dag(52, 0., 5., [1e8] * 2, inputs=[96., 48.])
    record = runtime.admit([(dag, 0)], [((52, 0), 0), ((52, 1), 0)])[52]
    step(runtime, 1., uavs=[[450, 0, 100], [100, 0, 100]])
    head, queued = [t.input_record.jobs[0] for t in record.tasks.values()]
    assert head.status == TransferStatus.PAUSED and queued.status == TransferStatus.QUEUED
    runtime.admit([], [((52, 0), 1), ((52, 1), None)])
    replacement, = record.tasks[0].input_record.jobs
    assert head.status == queued.status == TransferStatus.CANCELLED
    assert queued.start_time_s is None and queued.tx_energy_j == 0.
    assert head.remaining_bits == 72. and replacement.remaining_bits == 96.
    assert head.hop not in runtime.channels and isclose(head.tx_energy_j, .1)
    print("暂停余量/新目标完整输入", head.remaining_bits, replacement.remaining_bits, "排队/暂停 J",
          queued.tx_energy_j, head.tx_energy_j)
    step(runtime, 2., uavs=[[0, 0, 100], [100, 0, 100]])
    assert head.remaining_bits == replacement.remaining_bits == 72.
    assert set(record.holders["input", 0]) == {None}
    runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100], [650, 0, 100]])
    dag = make_dag(53, 0., 5., [1e8, 1e8], edges=[(0, 1)], outputs=[24., 1.])
    record = runtime.admit([(dag, 0)], [((53, 0), None), ((53, 1), 1)])[53]
    step(runtime, 1.)
    request, = runtime._waiting_routes
    runtime.admit([], [((53, 1), 0)])
    assert not runtime._waiting_routes and request.cancelled_s == 1. and not request.jobs
    step(runtime, 3.)
    assert record.status == DAGStatus.COMPLETED and isclose(record.ue_tx_energy_j, .1)
    print("等路目标 1 已撤销，只向 0 实发一次", record.ue_tx_energy_j, "J")


def check_handover(settings):
    """管理机变化只影响新选路，同轮互换两个目标不重传。"""
    print("\n[在途换管理机与互换目标]")
    positions = [[0, 0, 100], [100, 0, 100], [450, 0, 100], [380, 0, 100]]
    runtime = make_runtime(settings, [[0, 0, 0]], positions)
    dag = make_dag(56, 0., 5., [1e8] * 3, edges=[(0, 1), (0, 2)], outputs=[48., 1., 1.])
    record = runtime.admit([(dag, 0)], [((56, 0), None), ((56, 1), 3), ((56, 2), 3)])[56]
    step(runtime, 1., ue=[[150, 0, 0]])
    assert record.access_uav == 1
    original = record.tasks[2].predecessor_records[56, 0]
    runtime.admit([], [((56, 1), 2), ((56, 2), 3)])
    added = record.tasks[1].predecessor_records[56, 0]
    assert [j.hop.receiver for j in original.jobs] == [0, 3]
    assert [j.hop.receiver for j in added.jobs] == [1, 2]
    step(runtime, 2.)
    a, b = original.jobs[0], added.jobs[0]
    assert (a.remaining_bits, b.remaining_bits) == (30., 42.)
    runtime.admit([], [((56, 1), 3), ((56, 2), 2)])
    assert record.tasks[1].predecessor_records[56, 0] is original
    assert record.tasks[2].predecessor_records[56, 0] is added
    assert len(runtime._active_transfers) == 2 and len(list(record.iter_hops())) == 4
    step(runtime, 3.)
    assert (a.remaining_bits, b.remaining_bits) == (24., 36.)
    print("管理机 0→1，旧路 UE→0→3，新路 UE→1→2；目标互换后保留原跳", a.transfer_id, b.transfer_id,
          "余量 30/42 →", a.remaining_bits, b.remaining_bits)


def check_dependencies(settings):
    """改回持有完整数据的设备，旧目标收齐只解锁仍在原处的后继。"""
    print("\n[多前驱与多来源]")
    runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100], [100, 0, 100], [50, 0, 100]])
    dag = make_dag(54, 0., 5., [1e8, 4e8, 1e8, 1e8, 1e8],
                   edges=[(0, 2), (1, 2), (0, 3), (0, 4), (1, 4)], outputs=[18., 6., 1., 1., 1.])
    record = runtime.admit([(dag, 0)], [((54, i), d) for i, d in enumerate([None, None, 0, 0, None])])[54]
    step(runtime, 1.)
    task = record.tasks[2]
    original = task.predecessor_records[54, 0]
    runtime.admit([], [((54, 2), 1), ((54, 3), 0), ((54, 4), None)])
    step(runtime, 2.)
    assert original.finish_time_s == record.tasks[3].ready_time_s == 2.
    assert record.tasks[3].status == TaskStatus.QUEUED_COMPUTE
    assert not task.predecessor_arrival_s and task.start_time_s is None
    print("旧目标 0 收齐，(54,3) 入队，(54,2) 仍在 1 等待", task.predecessor_arrival_s)
    runtime.admit([], [((54, 2), 0), ((54, 3), 0), ((54, 4), 2)])
    assert task.predecessor_arrival_s == {(54, 0): 2.} and task.start_time_s is None
    assert not task.predecessor_records[54, 0].jobs
    direct, = record.tasks[4].predecessor_records[54, 0].jobs
    assert direct.hop == Hop(0, 2, LinkType.AIR_TO_AIR)
    print("持有者 UE/0，18 bit 从 UE 需 0.75s、从 0 需 0.075s，选", direct.hop)
    step(runtime, 4.)
    assert record.tasks[3].start_time_s == 2.
    assert task.predecessor_arrival_s == {(54, 0): 2., (54, 1): 3.5}
    assert task.start_time_s == 3.5 and isclose(direct.finish_time_s, 2.075)
    assert len(runtime.starts) == 5 and record.status == DAGStatus.COMPLETED
    print("改回 0 复用第一份，第二前驱按当前目标交付", task.predecessor_arrival_s, runtime.starts)

    print("\n[撤出与保位]")
    runtime = make_runtime(settings, [[0, 0, 0]], [[0, 0, 100]])
    dag = make_dag(55, 0., 5., [5e8, 2e7, 2e7], inputs=[1., 48., 1.])
    record = runtime.admit([(dag, 0)], [((55, i), None) for i in range(3)])[55]
    step(runtime, 1.)
    server = runtime.servers["ue", 0]
    assert [t.key[1] for t in server.queued] == [1, 2]
    runtime.admit([], [((55, 2), None), ((55, 1), 0)])
    assert [t.key[1] for t in server.queued] == [2] and server.running.task_key == (55, 0)
    step(runtime, 2.)
    runtime.admit([], [((55, 1), None), ((55, 2), None)])
    step(runtime, 3.)
    moved, kept = record.tasks[1], record.tasks[2]
    assert moved.past_queues == [(None, 0., 1.)] and moved.ready_time_s == 2.
    assert kept.ready_time_s == 0. and kept.start_time_s == 2.5 and moved.start_time_s == 2.6
    assert runtime.starts == [(55, 0), (55, 2), (55, 1)]
    print("保位/撤队重入开算顺序", runtime.starts, "旧等待", moved.past_queues,
          "重入等待", moved.ready_time_s, moved.start_time_s)


def main():
    """依次运行所有固定事件检查并记录通过状态。"""
    settings = load_settings(ROOT / "config")
    check_channel(settings)
    check_air(settings)
    check_sharing(settings, 170)
    settings = event_settings(settings)
    print("手算事件固定样例", settings.channel, settings.uav.transmit_power_w)
    check_sharing(settings, 290)
    check_energy(settings)
    check_resume(settings)
    check_reallocation(settings)
    check_routes(settings)
    check_queues(settings)
    check_deadline(settings)
    check_cpu_energy(settings)
    check_shared(settings)
    check_withdrawal(settings)
    check_reuse(settings)
    check_stages(settings)
    check_handover(settings)
    check_dependencies(settings)
    print("\nslot_runtime 全部通过")


if __name__ == "__main__":
    output = ROOT / "output/checks/slot_runtime"
    output.mkdir(parents=True, exist_ok=True)
    log = output / "check.log"
    with log.open("w", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream):
        main()
    print(log.read_text(encoding="utf-8"), end="")

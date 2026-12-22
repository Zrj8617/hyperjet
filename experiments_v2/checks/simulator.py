"""用固定动作验收 200 步回合、逐 DAG 对账和外生过程。"""

from collections import Counter
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output/checks/simulator"
sys.path.insert(0, str(ROOT))

from environment_v2.settings import load_settings
from environment_v2.simulator import Simulator
from experiments_v2.checks.slot_runtime import FixedChannel, TraceRuntime, event_settings, expected_gain, expected_rate, make_dag
from experiments_v2.checks.scenario import check_order, check_runtime
from experiments_v2.runs.baselines import format_metrics
from experiments_v2.runs.metrics import ENERGY_FIELDS, EpisodeMetrics, FlightStats, summarize
from experiments_v2.runs.readings import ScenarioReadings, pair_outcomes, summarize_pairs, summarize_scenario
from experiments_v2.runs.scenario import Pairing, ScenarioSimulator
from methods_v2.baselines.policies import _choose_heft, choose_backlog
from methods_v2.baselines.policies import choose_fixed, choose_local, fly_to, follow_users, sample_flight
from methods_v2.ers import ERS


def describe_dag(dag):
    """记录用于对照不同规则的所有 DAG 字段。"""
    return [
        dag.id, dag.ue_id, dag.arrival_time_s, dag.num_tasks,
        [list(edge) for edge in dag.edges], dag.input_bits.tolist(), dag.output_bits.tolist(),
        dag.cpu_cycles.tolist(), dag.levels.tolist(),
    ]


def check_empty(runtime):
    """核对重置后所有旧资源和事件均已清空。"""
    queues = {
        "DAG": len(runtime.dag_runtimes), "tasks": len(runtime.tasks),
        "CPU queues": sum(len(server.queued) for server in runtime.servers.values()),
        "CPU running": sum(server.running is not None for server in runtime.servers.values()),
        "link queues": sum(len(channel.queued) for channel in runtime.channels.values()),
        "link heads": sum(channel.active is not None for channel in runtime.channels.values()),
        "sending": len(runtime._active_transfers), "waiting routes": len(runtime._waiting_routes),
        "transfer bindings": len(runtime._bindings), "ready": len(runtime._ready_for_server),
        "events": len(runtime._events),
    }
    assert not any(queues.values()), queues
    print("重置后积压", queues)


def check_flight(settings):
    """通过正常步接口核对合速度、边界交点和指令能耗。"""
    # 单独检查手工坐标下的飞行，不用原场景的卸载候选。
    simulator = Simulator(settings._replace(user=replace(settings.user, arrival_probability=0.)))
    snap = simulator.reset(7, 1)
    start = np.array([[100., 100.], [796., 100.], [797., 500.], [0., 200.], [100., 200.]])
    snap.uav_positions[:, :2] = start
    raw = np.array([[30., 15.], [10., 0.], [6., 8.], [-10., 0.], [0., 0.]])
    command = raw.copy()
    command[0] = [30 / math.sqrt(5), 15 / math.sqrt(5)]
    np.testing.assert_allclose(fly_to(snap, start + raw, settings) * 15, command)
    empty = replace(snap, coverage=np.zeros_like(snap.coverage))
    rng = np.random.default_rng(731)
    actions = np.vstack([sample_flight(empty, rng) for _ in range(200)])
    fallback = np.vstack([follow_users(empty, settings, rng) for _ in range(200)])
    for name, vectors in [("随机", actions), ("跟随无用户", fallback)]:
        norms = np.linalg.norm(vectors, axis=1)
        assert (norms <= 1.).all() and .45 < np.mean(norms ** 2) < .55
        print(name, "最大长度/平均平方长度", norms.max(), np.mean(norms ** 2))
    coverage = empty.coverage.copy()
    coverage[0, 0] = True
    users = snap.ue_positions.copy()
    users[0, :2] = start[0] + raw[0]
    follow = replace(snap, coverage=coverage, ue_positions=users, manager_uav=np.zeros(len(users), int))
    np.testing.assert_allclose(follow_users(follow, settings, rng)[0] * 15, command[0])
    result, _ = simulator.step(raw / 15, [])
    actual = command.copy()
    actual[1:4] = [[4., 0.], [3., 4.], [0., 0.]]
    np.testing.assert_allclose(simulator.uav.positions[:, :2], start + actual)
    for i, flight in enumerate(result.flights):
        np.testing.assert_allclose(flight.command_mps, command[i])
        np.testing.assert_allclose(flight.actual_mps, actual[i])
        assert flight.out_of_bounds == (i in (1, 2, 3))
        assert math.isclose(flight.excess_m, [0, 6, 5, 10, 0][i])
        assert math.isclose(flight.energy_j, expected_energy(math.hypot(*command[i])))
        print("飞行", i, flight)
    assert len(result.flights) == 5
    assert math.isclose(result.flight_energy_j, sum(expected_energy(math.hypot(*v)) for v in command))


def expected_energy(speed):
    """按标定参数手算一秒推进能耗，诱导项用等价倒数形式。"""
    ratio = speed ** 2 / 32
    return (80 * (1 + 3 * speed ** 2 / 110 ** 2) + 80 / math.sqrt(math.hypot(1, ratio) + ratio)
            + .5 * .6 * 1.225 * .05 * .5 * speed ** 3)


def check_weight(dag):
    """独立重放首条任务的原始抽样，按标定公式核对每个节点的周期。"""
    rng = np.random.default_rng(np.random.SeedSequence([7, 1]).spawn(5)[3])
    count = int(rng.integers(5, 9))
    levels = int(rng.integers(2, 5))
    for _ in range(count - levels):
        rng.integers(levels)
    bits = rng.uniform(300000, 2800000, count)
    constants = rng.uniform(166666.7, 500000, count)
    powers = rng.choice(3, size=count, p=[.2, .7, .1])
    total = rng.uniform(1.2e9, 1.8e9)
    weights = [x * math.log2(max(2., x)) ** power * factor
               for x, power, factor in zip(bits / 27306.67, powers, constants)]
    np.testing.assert_array_equal(dag.input_bits, bits)
    np.testing.assert_allclose(dag.cpu_cycles, [total * w / sum(weights) for w in weights], rtol=1e-12)
    print("首条 DAG 总量/权重/各节点周期", total, weights, dag.cpu_cycles.tolist())


def check_dag(dag):
    """核对每条正常任务的层次、连边、数据规模、期限和整条算时。"""
    assert 3. <= dag.deadline_duration_s <= 5. and 5 <= dag.num_tasks <= 8
    assert 2 <= len(set(dag.levels)) <= 4 and len(dag.edges) == len(set(dag.edges))
    parents = np.bincount([child for _, child in dag.edges], minlength=dag.num_tasks)
    assert all(p < c and dag.levels[p] < dag.levels[c] for p, c in dag.edges)
    assert all(1 <= parents[n] <= 3 for n in range(dag.num_tasks) if dag.levels[n] > 0)
    assert np.all((300000 <= dag.input_bits) & (dag.input_bits <= 2800000))
    assert np.all((400000 <= dag.output_bits) & (dag.output_bits <= 2000000))
    assert (dag.cpu_cycles > 0).all() and 1.2e9 <= sum(dag.cpu_cycles) <= 1.8e9


def inject_boundary(simulator):
    """固定两个并发回传及一条末步本地任务，不混入随机样本。"""
    simulator.router.channel = simulator.runtime.channel_model = FixedChannel(simulator.settings.channel)
    simulator.ue.positions[:2, :2] = simulator.uav.positions[:2, :2] = [[0., 0.], [600., 600.]]
    simulator.uav.positions[2:, :2] = 300.

    def generate(slot, positions):
        if slot == 197:
            # 上传各 12 bit/s，199 s 同时回传，各发 12 bit，第二条还剩 30 bit。
            return [make_dag(i, 197., 200., [1.75 * 5e9], ue=i, inputs=[3.], outputs=[bits])
                    for i, bits in enumerate([12., 42.])]
        if slot == 199:
            return [make_dag(2, 199., 204., [1.2e9], ue=2)]
        return []

    simulator.arrival.generate = generate


def check_totals(paths, report):
    """直接读逐步记录，独立按到达归属复算分母、终态、时延及五项消耗。"""
    rows = [json.loads(line) for path in paths for line in path.read_text(encoding="utf-8").splitlines()]
    groups = {name: Counter() for name in ("", "covered_", "uncovered_", "early_")}
    active_count = old_count = moves = 0
    for row in rows:
        counts = row["decision"]
        assert counts["old_dags"] == active_count
        assert counts["offers"] == len(row["offers"])
        assert counts["covered_offers"] == sum(d["covered"] for d in row["offers"])
        assert counts["all_dags"] == counts["offers"] + active_count
        assert counts["covered_all"] == counts["covered_offers"] + counts["covered_old"]
        old_count += active_count
        active_count = 0 if row["done"] else len(row["active_ids"])
        moves += len(counts["moves"])
    assert report["coverage"]["old"]["total"] == old_count
    assert report["reassignment"]["changed"]["nodes"] == moves
    offers = {}
    completed_delay = expired_delay = 0.
    for row in rows:
        for offer in row["offers"]:
            key = offer["dag_id"]
            assert key not in offers
            names = ["", "covered_" if offer["covered"] else "uncovered_"]
            if offer["arrival_time_s"] < 196:
                names.append("early_")
            offers[key] = (names, offer["arrival_time_s"])
            for name in names:
                groups[name]["offers"] += 1
        for kind in ("completed", "timed_out"):
            for dag in row[kind + "_dags"]:
                names, at = offers.pop(dag["dag_id"])
                end = dag["finish_time_s"] if kind == "completed" else dag["settled_time_s"]
                elapsed = end - at
                if kind == "completed":
                    completed_delay += elapsed
                else:
                    expired_delay += elapsed
                for name in names:
                    groups[name][kind] += 1
                    groups[name]["total_delay_s"] += elapsed
        assert set(offers) == set(row["active_ids"])
        if row["done"]:
            for names, _ in offers.values():
                for name in names:
                    groups[name]["pending"] += 1
            offers.clear()
    for prefix, group in groups.items():
        n = group["offers"]
        assert n == group["completed"] + group["timed_out"] + group["pending"]
        for key in ("offers", "completed", "timed_out", "pending", "total_delay_s"):
            assert math.isclose(report[prefix + key], group[key], rel_tol=1e-12)
        for key, field in [("completed", "on_time_rate"), ("timed_out", "timeout_rate"),
                           ("pending", "pending_rate"), ("total_delay_s", "average_delay_s")]:
            value = report[prefix + field]
            assert math.isclose(value, group[key] / n) if n else value is None
    for kind, delay in [("completed", completed_delay), ("timed_out", expired_delay)]:
        count = report[kind]
        value = report[kind + "_average_delay_s"]
        assert math.isclose(report[kind + "_delay_s"], delay)
        assert math.isclose(value, delay / count) if count else value is None
    for field in ENERGY_FIELDS:
        assert math.isclose(report[field], math.fsum(row[field] for row in rows) / len(paths))
    assert report["finished_tasks"] == sum(row["finished_tasks"] for row in rows)
    print("逐步复算通过", [path.name for path in paths], json.dumps(report, ensure_ascii=False))


def run_episode(settings, mode):
    """使用正常接口逐步核对 ID、有效发送与计算增量、终点和重置。"""
    print(f"\n[{mode}] seed=7 episode=1")
    simulator = ScenarioSimulator(settings)
    snapshot = simulator.reset(7, 1)
    runtime = simulator.runtime
    ers = ERS(simulator.router, settings)
    policy = np.random.default_rng([7, 1, 101])
    metrics = EpisodeMetrics(settings.scheduling)
    boundary = mode == "boundary"
    readings = ScenarioReadings(settings, mode)
    segments = FlightStats(settings, simulator.region.centers, simulator.region.radius_m)
    if boundary:
        inject_boundary(simulator)
    history = {"dags": [], "ue": [], "uav": [], "deadlines": []}
    offers, terminals = {}, Counter()
    path = OUTPUT / f"{mode}.jsonl"
    previous = np.zeros(4)
    errors = np.zeros(5)
    with path.open("w", encoding="utf-8") as stream:
        for slot in range(200):
            assert snapshot.slot == slot
            assert snapshot.ue_positions is simulator.ue.positions
            assert snapshot.uav_positions is simulator.uav.positions
            before = replace(snapshot, ue_positions=snapshot.ue_positions.copy(),
                             uav_positions=snapshot.uav_positions.copy())
            history["ue"].append(before.ue_positions.tolist())
            history["uav"].append(before.uav_positions.tolist())
            for dag in before.new_dags:
                if not boundary:
                    check_dag(dag)
                    if dag.id == 0:
                        check_weight(dag)
                history["dags"].append(describe_dag(dag))
                history["deadlines"].append([dag.id, dag.arrival_time_s, dag.deadline_duration_s,
                                             dag.deadline_time_s])
            actions = np.zeros((settings.uav.count, 2))
            if boundary:
                placements = [((d.id, 0), d.id if d.id < 2 else None) for d in before.new_dags
                              if d.id in before.candidates]
            elif mode == "local":
                actions = follow_users(before, settings, policy)
                placements = choose_local(before, ers)
                assert all(execution is None for _, execution in placements)
            else:
                placements = choose_fixed(before, ers)
            readings.observe(before, runtime, None, simulator.region, {}, 0., placements)
            if boundary and slot == 199:
                assert {d.id for d in snapshot.old_dags} == {0, 1}
                assert not ({0, 1} & snapshot.decisions.keys())
                assert all(t.return_record and t.finish_time_s == 199. for t in runtime.tasks.values())
                print("199s 仅余回传，旧 DAG 2 条，待分配旧节点 0")
            result, following = simulator.step(actions, placements)
            assert simulator.runtime is runtime and runtime.now == slot + 1
            assert result.invalid_placements == 0 and result.done == (slot == 199)
            assert (following is None) == result.done
            metrics.add(before, result, placements)
            segments.add(before, actions, simulator.uav.positions)
            for record in (*runtime.completed, *runtime.expired):
                readings.record(record, runtime)
            assert len(result.offers) == len(before.new_dags)
            for offer in result.offers:
                assert offer.dag_id not in offers and offer.arrival_time_s == slot
                assert offer.covered == (offer.dag_id in before.candidates)
                assert offer.manager_uav == before.manager_uav[offer.ue_id]
                offers[offer.dag_id] = offer
            for dag in (*result.completed_dags, *result.timed_out_dags):
                terminals[dag.dag_id] += 1
                offer = offers[dag.dag_id]
                assert dag.arrival_time_s == offer.arrival_time_s
                assert slot <= dag.settled_time_s <= slot + 1
                if dag.finish_time_s is None:
                    assert dag in result.timed_out_dags and dag.settled_time_s == offer.deadline_time_s
                else:
                    assert dag in result.completed_dags and dag.finish_time_s <= offer.deadline_time_s
            assert offers.keys() - terminals.keys() == runtime.dag_runtimes.keys()
            assert len(runtime.dag_runtimes) == result.active_dags
            # 各步从逐 DAG 的完整账扣除步首旧账，含未决与已取消部分。
            def amounts(records):
                return np.array([sum(getattr(d, field) for d in records) for field in ENERGY_FIELDS[:-1]])

            active = amounts(runtime.dag_runtimes.values())
            delta = active + amounts(runtime.completed + runtime.expired) - previous
            previous = active
            flight = sum(expected_energy(math.hypot(*item.command_mps)) for item in result.flights)
            diff = np.abs(np.r_[delta, flight] - [getattr(result, key) for key in ENERGY_FIELDS])
            errors = np.maximum(errors, diff)
            assert diff.max() < 1e-8, diff
            np.testing.assert_allclose(simulator.uav.positions[:, :2] - before.uav_positions[:, :2],
                                       [f.actual_mps for f in result.flights], atol=1e-12)
            if following is not None:
                for field in ("ue_cpu_backlog_s", "uav_cpu_backlog_s", "ue_tx_backlog_bits", "uav_tx_backlog_bits"):
                    backlog = getattr(following, field)
                    assert getattr(before, field).shape == backlog.shape and (backlog >= 0.).all()
            senders = runtime.sender_energy[slot]
            for name in ("ue_tx", "tx", "return"):
                actual = sum(value for key, value in senders.items() if key.startswith(name + "/"))
                assert math.isclose(getattr(result, name + "_energy_j"), actual, abs_tol=1e-8)
            row = dict(slot=slot, **asdict(result), energy_error_j=diff.tolist(), sender_energy_j=senders,
                       decision=metrics.step, placements=placements)
            stream.write(json.dumps(row) + "\n")
            if slot >= 195:
                print(slot, "到达/按时/超时/算完/活动/done", len(result.offers), len(result.completed_dags),
                      len(result.timed_out_dags), result.finished_tasks, result.active_dags, result.done)
            snapshot = following
    for record in runtime.dag_runtimes.values():
        readings.record(record, runtime)
    readings.finish(runtime, metrics, OUTPUT / f"{mode}.npz")
    details = summarize_scenario([(metrics, segments, readings)])
    (OUTPUT / f"{mode}_summary.json").write_text(json.dumps(details, allow_nan=False, indent=2), encoding="utf-8")
    with (OUTPUT / f"{mode}_dags.jsonl").open("w", encoding="utf-8") as file:
        for record in readings.records.values():
            file.write(json.dumps(record, allow_nan=False) + "\n")
    assert math.isclose(sum(details["device_wait_s"].values()),
                        sum(cpu["queue_s"] for cpu in details["cpu"].values()), abs_tol=1e-8)
    print("独立活动时长与逐跳能耗对账", details["links"])
    missing = len(offers.keys() - terminals.keys() - runtime.dag_runtimes.keys())
    unknown = len(terminals.keys() - offers.keys())
    duplicates = sum(count - 1 for count in terminals.values())
    assert (missing, duplicates, unknown, metrics.invalid) == (0, 0, 0, 0)
    print(f"无法解释缺失/重复/未知/非法={missing}/{duplicates}/{unknown}/{metrics.invalid}",
          "未决 ID", sorted(runtime.dag_runtimes))
    print("逐步能耗最大绝对差 J", dict(zip(ENERGY_FIELDS, errors)))
    report = metrics.report()
    check_totals([path], report)
    if boundary:
        assert [d.dag_id for d in result.completed_dags] == [0]
        assert [d.dag_id for d in result.timed_out_dags] == [1]
        assert result.completed_dags[0].finish_time_s == result.timed_out_dags[0].settled_time_s == 200.
        assert result.active_ids == (2,) and offers[2].deadline_time_s == 204.
        assert report["early_offers"] == 0 and "N/A" in format_metrics(report)
        expired, = runtime.expired
        task = expired.tasks[0]
        assert task.finish_time_s == 199. and task.return_record.jobs[0].remaining_bits == 30.
        assert result.return_energy_j == .2 and report["total_delay_s"] == 6.
        print("200s 交付/超时/未决", result.completed_dags, result.timed_out_dags, result.active_ids,
              "超时任务 CPU 完成/未送达 bit", task.finish_time_s, task.return_record.jobs[0].remaining_bits)
    else:
        totals = np.array([sum(row[7]) for row in history["dags"]])
        print("总周期最小/最大/平均", totals.min(), totals.max(), totals.mean(),
              "本地独算秒", totals.min() / 2e8, totals.max() / 2e8,
              "无人机独算秒", totals.min() / 5e9, totals.max() / 5e9)
        assert report["early_pending"] == 0
        if mode == "local":
            assert report["completed"] == 0 and report["completed_average_delay_s"] is None
            assert all(report[field] == 0 for field in ENERGY_FIELDS[:-1])
    simulator.reset(7, 2)
    assert simulator.runtime is not runtime
    check_empty(simulator.runtime)
    return history, metrics, path


def compare_samples(first, second):
    """逐帧核对外生样本，飞行轨迹应随规则改变。"""
    assert len(first["ue"]) == len(second["ue"]) == 200
    for field in ("ue", "dags", "deadlines"):
        assert first[field] == second[field]
    changed = sum(a != b for a, b in zip(first["uav"], second["uav"]))
    assert changed > 0
    print("同种子切换规则，UE/到达/DAG/期限差异均为 0，UAV 位置不同帧数", changed)


def check_invalid(settings):
    """分别核对漏分配、重复、非法设备、已开算和未知任务。"""
    for case in ("漏子任务", "重复", "节点不在候选内", "已开算", "未知编号"):
        simulator = Simulator(settings)
        snapshot = simulator.reset(7, 1)
        actions = np.zeros((settings.uav.count, 2))
        ers = ERS(simulator.router, settings)
        local = choose_local(snapshot, ers)
        key, _ = local[0]
        if case == "已开算":
            _, snapshot = simulator.step(actions, local)
            key = next(k for k, t in snapshot.tasks.items() if t.remaining_s > 0)
            local = choose_local(snapshot, ers)
            assert key not in dict(local)
            local.append((key, None))
        elif case == "未知编号":
            key = (9999, 0)
            local.append((key, None))
        elif case == "漏子任务":
            local.pop(0)
        elif case == "重复":
            local.append(local[0])
        else:
            local[0] = (key, settings.uav.count)
        result, _ = simulator.step(actions, local)
        assert result.invalid_placements == 1
        if case != "未知编号":
            failed, = [d for d in result.timed_out_dags if d.dag_id == key[0]]
            assert failed.finish_time_s is None and failed.settled_time_s == snapshot.slot
            assert key[0] not in result.active_ids
            assert all(k[0] != key[0] for k in simulator.runtime.tasks)
            assert result.compute_energy_j == result.tx_energy_j == result.return_energy_j == 0.
        else:
            assert all(d.dag_id != key[0] for d in result.timed_out_dags)
        try:
            EpisodeMetrics(settings.scheduling).add(snapshot, result, local)
        except ValueError as error:
            assert str(error) == "invalid_placements=1"
        else:
            raise AssertionError("非法放置未报错")
        print(f"{case}：DAG {key[0]}，非法放置 {result.invalid_placements}，检查通过")


def make_fixture(settings, positions, arrivals, *, runtime_class=ScenarioSimulator.runtime_class):
    """通过真实时隙接口推进固定到达和几何样例。"""
    config = settings._replace(user=replace(settings.user, arrival_probability=0., stationary=True))
    sim = ScenarioSimulator(config)
    sim.runtime_class = runtime_class
    sim.reset(7, 1)
    sim.ue.positions[0, :2] = [400., 400.]
    sim.uav.positions[:, :2] = [*positions, [0., 0.], [800., 0.], [0., 800.]]
    sim.arrival.generate = lambda slot, users: arrivals.get(slot, [])
    sim.snapshot = sim._make_snapshot(0)
    return sim


def check_access(settings):
    """两机依次离开和进入覆盖，核对两种到达分组的旧节点及原机留用。"""
    print("\n[真实接口失联与恢复]")
    arrivals = {
        0: [make_dag(0, 0., 5., [1e8, 1e8], edges=[(0, 1)], inputs=[1e9, 0])],
        1: [make_dag(1, 1., 6., [5e8, 1e8], edges=[(0, 1)])],
        2: [make_dag(2, 2., 7., [2e8])],
    }
    sim = make_fixture(settings, [(205., 400.), (610., 400.)], arrivals)
    ers = ERS(sim.router, settings)
    metrics = EpisodeMetrics(settings.scheduling)
    actions = np.zeros((5, 2))

    def execute(plan):
        snap = sim.snapshot
        result, after = sim.step(actions, plan)
        metrics.add(snap, result, plan)
        print("步/管理机/覆盖/已提交/新旧分子分母/改派", snap.slot, snap.manager_uav[0],
              snap.coverage[0].tolist(), plan, [(metrics.step[c], metrics.step[n]) for c, n in
              (("covered_offers", "offers"), ("covered_old", "old_dags"))], metrics.step["moves"])
        assert result.invalid_placements == 0
        return after

    actions[0, 0] = -1
    snap = execute([((0, 0), 0), ((0, 1), None)])
    assert not snap.decisions and not snap.coverage[0].any()
    original = sim.runtime.tasks[0, 0].input_record.jobs[0]
    remaining = original.remaining_bits
    assert 0 < remaining < 1e9
    actions[:, 0] = [0., -1., 0., 0., 0.]
    snap = execute([])
    actions.fill(0.)
    assert snap.manager_uav[0] == 1 and snap.candidates[0] == (None, 1)
    assert snap.decisions == {0: (0, 1), 1: (1,), 2: (0,)}
    assert snap.tasks[1, 0].device is None and snap.tasks[1, 0].remaining_s == 1.5
    assert snap.tasks[0, 0].device == 0 and original.remaining_bits == remaining
    assert snap.choices((0, 0)) == (None, 1, 0) and snap.choices((0, 1)) == (None, 1)
    assert math.isinf(ers.data_duration(snap, arrivals[0][0], "input", 0, 0))
    scores = {}
    b = choose_backlog(snap, ers, scope="B", trials=scores)
    assert set(scores[0]) == {0, 1} and dict(b)[0, 1] != 0
    assert len({v for (d, _), v in b if d == 0 and v is not None}) <= 1
    # 旧任务 1 的前驱仍需 1.5 s，输出 1 bit。管理机 1 到 UE 的回传也是 1 bit。
    finish = 1.5 + 1. / expected_rate(expected_gain(195), .1, 20e6) + .02
    back = 1. / expected_rate(expected_gain(195), 1., 20e6)
    single = replace(snap, new_dags=[], old_dags=(arrivals[1][0],))
    alone = {}
    choose_backlog(single, ers, scope="B", trials=alone)
    assert math.isclose(alone[1][1], finish + back, rel_tol=1e-12)
    print("运行前驱剩余 1.5s，单独/与其他任务竞争时估计", alone[1][1], scores[1][1])
    print("原机只准原节点留用，断链估时 inf，B 分机试排", scores, b)
    plan = [((0, 0), 0), ((0, 1), 1), ((1, 1), 1), ((2, 0), None)]
    _, denied, errors = sim._validate_placements([plan[0], ((0, 1), 0), *plan[2:]])
    assert denied == {0} and errors == 1
    assert sum(k == "deadline" and d == 0 for _, _, k, d in sim.runtime._events) == 1
    snap = execute(plan)
    assert original.remaining_bits == remaining and original.cancelled_s is None
    assert sim.runtime.dag_runtimes[0].dag is arrivals[0][0]
    assert sim.runtime.dag_runtimes[1].tasks[0].start_time_s == 1.
    execute([((0, 0), 1), ((0, 1), None), ((1, 1), None), ((2, 0), None)])
    assert original.cancelled_s == 3. and sim.runtime.tasks[0, 0].input_record.jobs[0].payload_bits == 1e9
    report = metrics.report()
    counts = report["coverage"]
    for name, n, d in (("new", 2, 3), ("old", 5, 6), ("all", 7, 9)):
        assert counts[name] == dict(covered=n, total=d, rate=n/d)
    assert report["offers"] == 3 and report["reassignment"]["changed"]["nodes"] == 5
    assert report["distinct"]["changed"]["nodes"] == 3 and report["distinct"]["changed"]["dags"] == 2
    assert report["reassignment"]["changed"]["cycles"] == 5e8
    print("覆盖、节点次/去重", counts, report["reassignment"]["changed"], report["distinct"]["changed"])


def check_live_transfer(settings):
    """在正常载荷范围用真实 step 同时验证取消和共享，入口在 0.995 s 算完。"""
    print("\n[真实 step 同轮取消与共享]")
    dag = make_dag(0, 0., 4., [199e6, 3e8, 3e8, 3e8, 401e6],
                   edges=[(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4)],
                   inputs=[1e6] * 5, outputs=[2e6] * 5)
    check_dag(dag)
    sim = make_fixture(settings, [(325., 400.), (475., 400.)], {0: [dag]}, runtime_class=TraceRuntime)
    ers = ERS(sim.router, settings)
    flight = np.zeros((5, 2))

    def submit(devices):
        ranks = ers.rank_tasks(sim.snapshot)
        plan = [(key, devices[key[1]]) for key in sorted(ranks, key=lambda k: (-ranks[k], k))]
        print("提交", plan)
        result, _ = sim.step(flight, plan)
        assert not result.invalid_placements
        return result

    first = submit([None, 0, 1, 1, 1])
    runtime = sim.runtime
    record = runtime.dag_runtimes[0]
    a, b, c = [record.tasks[i].predecessor_records[0, 0] for i in (1, 2, 3)]
    assert b is c and record.tasks[0].finish_time_s == .995
    revoked, kept = a.jobs[0], b.jobs[0]
    rate = expected_rate(expected_gain(75), .05, 10e6)
    left = 2e6 - rate * .005
    for job in (revoked, kept):
        np.testing.assert_allclose([job.remaining_bits, job.sending_s, job.tx_energy_j,
                                    job.bandwidth_hz, job.power_w, job.rate_bps, job.predicted_finish_s],
                                   [left, .005, .00025, 10e6, .05, rate, 1. + left / rate])
    print("步首活动 ID", [j.transfer_id for j in runtime._active_transfers.values()],
          "每跳已发/剩余/预计完成/耗能", 2e6 - kept.remaining_bits, kept.remaining_bits,
          kept.predicted_finish_s, kept.tx_energy_j)
    second = submit([None, None, 1, None, 1])
    assert revoked.cancelled_s == 1. and revoked.finish_time_s is revoked.predicted_finish_s is None
    assert record.tasks[2].predecessor_records[0, 0] is b
    assert record.tasks[3].predecessor_records[0, 0].jobs == ()
    assert record.tasks[1].start_time_s == 1. and record.tasks[3].start_time_s is None
    shares = dict(runtime.shares)[1.]
    assert list(shares) == [kept.hop]
    np.testing.assert_allclose(shares[kept.hop], [20e6, .1, 2 * rate])
    duration = left / (2 * rate)
    np.testing.assert_allclose([runtime.remaining[1.][kept.hop], kept.finish_time_s, revoked.tx_energy_j,
                                first.ue_tx_energy_j, second.ue_tx_energy_j, record.ue_tx_energy_j],
                               [left, 1. + duration, .00025, .0005, duration * .1, .0005 + duration * .1])
    assert record.tasks[2].start_time_s == kept.finish_time_s
    assert set(record.holders["predecessor", 0]) == {None, 1}
    print("取消/共享保留 ID", revoked.transfer_id, kept.transfer_id, "撤销余量/J", revoked.remaining_bits,
          revoked.tx_energy_j, "保留跳重分时余量/交付/累计J", runtime.remaining[1.][kept.hop],
          kept.finish_time_s, kept.tx_energy_j, "两步 UE J/合计", first.ue_tx_energy_j,
          second.ue_tx_energy_j, record.ue_tx_energy_j)


def check_estimates(settings):
    """已完成前驱的原地、在途与换目标三种估时。"""
    dag = make_dag(0, 0., 5., [1e8, 1e8], edges=[(0, 1)], outputs=[2e8, 1.])
    sim = make_fixture(settings, [(400., 400.), (500., 400.)], {0: [dag]})
    ers = ERS(sim.router, settings)
    _, snap = sim.step(np.zeros((5, 2)), [((0, 0), None), ((0, 1), 0)])
    assert snap.decisions == {0: (1,)} and set(ers.rank_tasks(snap)) == {(0, 1)}
    times = [ers.data_duration(snap, dag, "predecessor", 0, target) for target in (None, 0, 1)]
    expected = [0., 2e8 / expected_rate(expected_gain(0), .1, 20e6) - .5,
                2e8 / expected_rate(expected_gain(100), .1, 20e6)]
    np.testing.assert_allclose(times, expected, rtol=1e-12)
    print("已完成前驱的 UE 已有/原机余量/新机全量估时", times)
    result, _ = sim.step(np.zeros((5, 2)), [((0, 0), 0), ((0, 1), 0)])
    assert result.invalid_placements == 1 and result.timed_out_dags[0].settled_time_s == 1.
    assert not result.active_ids and not sim.runtime.channels and not sim.runtime._events
    result, _ = sim.step(np.zeros((5, 2)), [((0, 1), 0)])
    assert result.invalid_placements == 1 and not result.timed_out_dags
    print("已完成节点非法重提释放在途资源，已结算 DAG 重提不重复超时")


def switch_manager(settings, targets):
    """让管理机从 0 变为 1，旧首跳 UE→0 断链暂停。"""
    edges = [(0, i + 1) for i in range(len(targets))]
    dag = make_dag(0, 0., 4., [199e6] + [1e8] * len(targets), edges=edges,
                   outputs=[2e6] + [4e5] * len(targets))
    sim = make_fixture(settings, [(490., 400.), (95., 400.)], {0: [dag]})
    sim.ue.positions[0, 0] = 300.
    sim.uav.positions[2:, :2] = [[20., 400.], [560., 400.], [800., 400.]]
    sim.snapshot = sim._make_snapshot(0)
    assert sim.snapshot.manager_uav[0] == 0
    flight = np.zeros((5, 2))
    flight[:2, 0] = 1.
    plan = [((0, i), device) for i, device in enumerate((None, *targets))]
    first, snap = sim.step(flight, plan)
    np.testing.assert_equal(snap.uav_positions[:3, :2], [[505., 400.], [110., 400.], [20., 400.]])
    assert snap.manager_uav[0] == 1 and 2 in snap.candidates[0]
    assert not first.invalid_placements
    return sim, first, snap


def check_reroute(settings):
    """改派目标不能继承已断开的旧前缀。"""
    sim, first, snap = switch_manager(settings, (1,))
    record = sim.runtime.dag_runtimes[0]
    dag = record.dag
    child = record.tasks[1]
    old = child.predecessor_records[0, 0]
    head, tail = old.jobs
    assert [head.hop.receiver, tail.hop.receiver] == [0, 1] and head.status.value == "paused"
    ers = ERS(sim.router, settings)
    times = [ers.data_duration(snap, dag, "predecessor", 0, i) for i in (1, 2)]
    upload = 2e6 / expected_rate(expected_gain(190), .1, 20e6)
    relay = 2e6 / expected_rate(expected_gain(90, air=True), 1., 20e6)
    second, _ = sim.step(np.zeros((5, 2)), [((0, 1), 2)])
    route = child.predecessor_records[0, 0]
    path = [j.hop.receiver for j in route.jobs]
    print("管理机 0→1，UE→0→1 改派后", path, "原目标/新目标估时", times,
          "旧跳状态/撤销秒", [(j.status.value, j.cancelled_s) for j in old.jobs],
          "首跳已发/余量/J", 2e6 - head.remaining_bits, head.remaining_bits, head.tx_energy_j,
          "新跳发送量", [j.payload_bits - j.remaining_bits for j in route.jobs],
          "开算秒/两步及累计UE能耗", child.start_time_s, first.ue_tx_energy_j,
          second.ue_tx_energy_j, record.ue_tx_energy_j)
    assert not second.invalid_placements
    assert path == [1, 2] and route.source is None and math.isinf(times[0])
    assert all(j.cancelled_s == 1. and j.finish_time_s is None for j in old.jobs)
    assert tail.source_ready_s is None and set(record.holders["predecessor", 0]) == {None, 1, 2}
    np.testing.assert_allclose([times[1], child.start_time_s, head.remaining_bits, head.tx_energy_j,
                                first.ue_tx_energy_j, second.ue_tx_energy_j, record.ue_tx_energy_j],
                               [upload + relay, 1. + upload + relay, 2e6 * (1. - .005 / upload), .0005,
                                .0005, .1 * upload, .0005 + .1 * upload])
    assert not record.requests and not sim.runtime.channels and len(second.completed_dags) == 1

    # 新路径分别给旧目标 1、旧中继 0 提前送齐数据。
    for kept, moved in ((1, 2), (3, 0)):
        sim, _, _ = switch_manager(settings, (kept, kept))
        record = sim.runtime.dag_runtimes[0]
        child = record.tasks[1]
        head, tail = child.predecessor_records[0, 0].jobs
        result, _ = sim.step(np.zeros((5, 2)), [((0, 1), kept), ((0, 2), moved)])
        received = record.holders["predecessor", 0][1 if kept == 1 else 0]
        backlog = sim.runtime.get_backlogs()[2][0]
        print("留用/改派", kept, moved, "收齐/旧首跳撤销/旧次跳撤销或送达/开算/UE积压",
              received, head.cancelled_s, tail.cancelled_s or tail.finish_time_s, child.start_time_s, backlog)
        assert not result.invalid_placements and len(result.completed_dags) == 1
        assert head.cancelled_s == received and not sim.runtime.channels and backlog == 0.
        if kept == 1:
            assert tail.cancelled_s == child.start_time_s == received
        else:
            assert tail.source_ready_s == received and tail.finish_time_s == child.start_time_s


def check_unreachable(settings):
    """同一 UE 的上游断链只阻塞原依赖链，独立 DAG 仍可用本地 CPU。"""
    blocked = make_dag(0, 0., 5., [4.97e9, 1e8, 1e8], edges=[(0, 1), (1, 2)],
                       inputs=[3e5, 0., 0.], outputs=[2e6, 4e5, 4e5])
    other = make_dag(1, 1., 5., [1e6], inputs=[2.8e6], outputs=[4e5])
    sim = make_fixture(settings, [(350., 400.), (745., 400.)], {0: [blocked], 1: [other]})
    flight = np.zeros((5, 2))
    flight[1, 0] = 1.
    result, snap = sim.step(flight, [((0, 0), 1), ((0, 1), 0), ((0, 2), 0)])
    assert not result.invalid_placements and snap.decisions == {0: (1, 2), 1: (0,)}
    ers = ERS(sim.router, settings)
    times = [ers.data_duration(snap, blocked, "predecessor", 0, d) for d in snap.choices((0, 1))]
    assert all(map(math.isinf, times)) and snap.candidates[0] == (None, 0)
    trials = {}
    alone = choose_backlog(replace(snap, old_dags=()), ers, scope="B")
    plan = choose_backlog(snap, ers, scope="B", trials=trials)
    direct = choose_backlog(snap, ers)
    table = (snap.uav_cpu_backlog_s.copy(), snap.ue_cpu_backlog_s.copy())
    _choose_heft(snap, ers, [table] * 5, scope="B")
    print("断链候选估时/独立单排/B试排/B正式/C正式/UE及机0空闲秒", times, alone,
          trials, plan, direct, table[1][0], table[0][0])
    # 只给估时函数传入持有完整前驱结果的孤立机，核对回传无路时的计算占用。
    isolated = replace(snap, new_dags=[], candidates={0: (1,)})
    loads = (snap.uav_cpu_backlog_s.copy(), snap.ue_cpu_backlog_s.copy())
    placed = _choose_heft(isolated, ers, [loads] * 5)
    back = ers.return_duration(snap, 0, 1, 4e5)
    print("仅回传无路，放置/回传/机1空闲秒", placed, back, loads[0][1])
    assert math.isinf(back) and math.isclose(loads[0][1], .04)
    assert math.isinf(trials[0][0]) and math.isclose(trials[1][0], .005)
    assert plan == direct and plan[-1:] == alone == [((1, 0), None)]
    assert math.isclose(table[1][0], .005) and table[0][0] == 0.
    result, _ = sim.step(np.zeros_like(flight), plan)
    assert [d.dag_id for d in result.completed_dags] == [1] and result.active_ids == (0,)
    assert all(sim.runtime.tasks[0, i].start_time_s is None for i in (1, 2))
    print("独立 DAG 交付", result.completed_dags, "仍在等数据", result.active_ids)


def check_labels(settings):
    """交换跨机交付和中继请求的先后顺序，物理跳及两个用途子集均不变。"""
    samples = []
    for targets in ((0, None), (None, 0)):
        dag = make_dag(0, 0., 4., [1e8] * 3, edges=[(0, 1), (0, 2)],
                       inputs=[3e5, 0., 0.], outputs=[1e6, 4e5, 4e5])
        sim = make_fixture(settings, [(400., 400.), (750., 400.)], {0: [dag]})
        plan = [((0, i), d) for i, d in enumerate((1, *targets))]
        readings = ScenarioReadings(settings, "C")
        readings.observe(sim.snapshot, sim.runtime, None, sim.region, {}, 0., plan)
        result, _ = sim.step(np.zeros((5, 2)), plan)
        record, = sim.runtime.completed
        a, b = [record.tasks[i].predecessor_records[0, 0] for i in (1, 2)]
        shared = a.jobs[0]
        assert shared is b.jobs[0] and sorted([len(a.jobs), len(b.jobs)]) == [1, 2]
        readings.record(record, sim.runtime)
        traffic = readings.traffic
        air = traffic["air_to_air/predecessor"]
        down = traffic["air_to_ground/predecessor"]
        cross = traffic["cross_uav"]
        relay = traffic["air_to_air/predecessor/relayed"]
        forwarded = traffic["air_to_ground/predecessor/forwarded"]
        print("请求顺序", targets, "共享跳", shared.transfer_id, "空空/跨机/中继/转发(跳,bit,J)",
              [(r["jobs"], r["sent_bits"], r["energy_j"]) for r in (air, cross, relay, forwarded)],
              "普通发送J(逐跳/步/DAG)", readings.transfer_energy["tx_energy_j"],
              result.tx_energy_j, record.tx_energy_j)
        assert air["jobs"] == down["jobs"] == 1 and air["sent_bits"] == down["sent_bits"] == 1e6
        assert math.isclose(air["energy_j"], 1e6 / expected_rate(expected_gain(350, air=True), 1., 20e6))
        assert math.isclose(readings.transfer_energy["tx_energy_j"], result.tx_energy_j)
        assert math.isclose(record.tx_energy_j, result.tx_energy_j)
        samples.append((air, down, cross, relay, forwarded))
    assert samples[0] == samples[1]
    assert cross == relay == air and forwarded == down


def check_waits(settings):
    """按事件分段核对前驱等待、撤队和换机补传，含重新就绪前到期。"""
    for deadline in (4., 1.125):
        dag = make_dag(0, 0., deadline, [1e8, 2e8, 1e8], edges=[(0, 2)], outputs=[6., 1., 1.])
        sim = make_fixture(settings, [(400., 400.), (500., 400.)], {0: [dag]})
        sim.router.channel = sim.runtime.channel_model = FixedChannel(settings.channel)
        readings = ScenarioReadings(settings, "C")
        for plan in ([((0, i), None) for i in range(3)], [((0, 2), 0)]):
            readings.observe(sim.snapshot, sim.runtime, None, sim.region, {}, 0., plan)
            result, _ = sim.step(np.zeros((5, 2)), plan)
            assert not result.invalid_placements
        record, = sim.runtime.completed + sim.runtime.expired
        readings.record(record, sim.runtime)
        child = record.tasks[2]
        job, = child.predecessor_records[0, 0].jobs
        print("截止/初次就绪至撤队/补传起止/开算/等待统计", deadline, child.past_queues,
              job.start_time_s, job.finish_time_s or job.cancelled_s, child.start_time_s, readings.wait)
        assert child.past_queues == [(None, .5, 1.)] and job.start_time_s == 1.
        assert child.start_time_s == (1.25 if deadline == 4. else None)
        assert readings.wait["queue_s"] == .5
        assert readings.wait["predecessor_s"] == .5 + min(6. / 24., deadline - 1.)


def check_rules(settings):
    """用同一组两步到达核对跨轮换机、试排、实际积压和相对排序。"""
    arrivals = {
        0: [make_dag(0, 0., 5., [1e10, 5e8], inputs=[3e5, 3e5], outputs=[4e5, 4e5])],
        1: [make_dag(1, 1., 6., [7e8], inputs=[3e5], outputs=[4e5])],
    }
    pairing = Pairing()
    pairing.matrix = {k: (-83, "grid", k) for k in "ABC"}
    for scope in "ABC":
        sim = make_fixture(settings, [(400., 400.), (500., 400.)], arrivals)
        ers = ERS(sim.router, settings)
        readings = ScenarioReadings(settings, scope)
        metrics = EpisodeMetrics(settings.scheduling)
        for slot in range(2):
            snap = sim.snapshot
            ranks = ers.rank_tasks(snap)
            scores = {}
            original = snap.uav_cpu_backlog_s.copy()
            queue = sim.runtime.servers["uav", 0].queued
            before = [t.key for t in queue]
            plan = choose_backlog(snap, ers, scope=scope, trials=scores)
            np.testing.assert_array_equal(original, snap.uav_cpu_backlog_s)
            assert before == [t.key for t in queue]
            print(scope, slot, "rank/积压/队列/试排/提交", ranks, original.tolist(), before, scores, plan)
            if slot == 0:
                assert [d for _, d in plan] == ([0, 1] if scope == "C" else [0, 0])
            if slot == 1 and scope == "B":
                assert [k for k, _ in plan] == [(1, 0), (0, 1)]
                assert before == [(0, 1)] and dict(plan)[0, 1] == 1
                assert math.isclose(original[0], snap.tasks[0, 0].remaining_s + .1)
                # 机 0 保留原排队节点一次，总时长为原积压加独占回传。
                back = sim.router.back(0, 0, 4e5, snap.ue_positions, snap.uav_positions)
                delivery = original[0] + sim.router.transfer_duration_s(
                    back.hops[0], 4e5, snap.ue_positions, snap.uav_positions)
                assert math.isclose(scores[0][0], delivery), (scores, delivery)
                print("B 原机预计交付，积压只计一次", delivery, scores[0][0])
            readings.observe(snap, sim.runtime, None, sim.region, scores, 0., plan)
            result, _ = sim.step(np.zeros((5, 2)), plan)
            pairing.compare(scope, snap, sim.region.centers, plan, sim.uav.positions)
            metrics.add(snap, result, plan)
        if scope == "B":
            old = sim.runtime.dag_runtimes[0]
            first, second = old.tasks.values()
            assert first.start_time_s < 1. and first.finish_time_s is None and first.execution_node == 0
            assert second.execution_node == 1 and 1. < second.start_time_s < 2.
            assert len(second.past_queues) == 1 and second.past_queues[0][0] == 0
            incoming, = sim.runtime.completed
            competitor = incoming.tasks[0]
            readings.record(incoming, sim.runtime)
            # 再推进一步，按终态核对原机和新机的排队区间。
            snap = sim.snapshot
            assert 0 not in snap.decisions
            result, _ = sim.step(np.zeros((5, 2)), [])
            metrics.add(snap, result, [])
            for record in sim.runtime.completed:
                readings.record(record, sim.runtime)
            assert readings.records[0]["started_uavs"] == [0, 1]
            expected = 1. - second.past_queues[0][1]
            assert math.isclose(readings.device_wait["uav0"], expected, abs_tol=1e-9)
            assert second.input_record.jobs[0].hop.sender_key == ("uav", 0)
            assert second.start_time_s == second.input_record.finish_time_s < competitor.input_record.finish_time_s
            assert competitor.start_time_s == second.finish_time_s
            waiting = competitor.start_time_s - competitor.input_record.finish_time_s
            assert math.isclose(readings.device_wait["uav1"], waiting)
            print("新旧输入到达/开算", [(t.key, t.input_record.finish_time_s, t.start_time_s)
                                        for t in (competitor, second)])
            print("B 两轮实际开算及两机等待", readings.records[0]["starts"], readings.device_wait)


def check_pairs():
    """合成同局五种终态变化，包含无到达用户。"""
    left, right = {}, {}
    for i, (ue, a, b) in enumerate([(0, "timed_out", "completed"), (1, "completed", "timed_out"),
                                    (2, "completed", "completed"), (2, "timed_out", "timed_out"),
                                    (0, "pending", "timed_out")]):
        left[i] = dict(ue=ue, hotspot=i % 2, covered=i > 1, status=a)
        right[i] = dict(left[i], status=b)
    pair = pair_outcomes(left, right, 4)
    result = summarize_pairs([pair])
    users = result["users"]["all"]
    assert list(result["dags"].values()) == [1] * 5
    assert [users[k] for k in ("improved", "tied", "declined", "empty")] == [1] * 4
    assert users["median"] == 0 and math.isclose(users["mean"], -1/6)
    assert summarize_pairs([pair, pair])["users"]["all"]["active"] == 6
    print("同 DAG 和 UE 配对", result)


def main():
    """分开核对手工事件、正常回合、跨回合分母和非法动作。"""
    settings = load_settings(ROOT / "config")
    assert settings.scheduling.episode_slots == settings.scheduling.arrival_slots == 200
    assert settings.channel.min_received_power_dbm == -80 and settings.scheduling.result_return
    assert settings.uav.transmit_power_w == settings.user.transmit_power_w == .1
    assert (settings.region.side_length_m, settings.region.hotspot_radius_m,
            settings.region.min_hotspots, settings.region.max_hotspots) == (800., 120., 3, 3)
    assert (settings.channel.air_range_m, settings.channel.total_bandwidth_hz,
            settings.channel.los_loss_db, settings.channel.nlos_loss_db) == (None, 20e6, 1.2, 23.)
    assert (settings.uav.altitude_m, settings.uav.count, settings.user.count) == (100., 5, 60)
    assert settings.user.cpu_frequency_hz == 2e8 and settings.uav.cpu_frequency_hz == 5e9
    assert settings.dag.min_cycles > settings.scheduling.max_deadline_s * settings.user.cpu_frequency_hz
    check_flight(settings)
    fixture = event_settings(settings)
    check_access(fixture)
    check_live_transfer(settings)
    check_estimates(settings)
    check_reroute(fixture)
    check_unreachable(fixture)
    check_labels(fixture)
    check_waits(fixture)
    check_order()
    check_runtime(fixture)
    check_rules(fixture)
    check_pairs()
    first, fixed, path = run_episode(settings, "episode")
    second, local, other = run_episode(settings, "local")
    compare_samples(first, second)
    print("截止样例", first["deadlines"][:3], first["deadlines"][-3:])
    (OUTPUT / "sample.json").write_text(json.dumps(first), encoding="utf-8")
    injected = settings._replace(user=replace(settings.user, arrival_probability=0., stationary=True))
    run_episode(injected, "boundary")
    check_totals([path, other], summarize([fixed, local]))
    check_invalid(settings)
    print("\nsimulator 全部通过")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log = OUTPUT / "check.log"
    with log.open("w", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream):
        main()
    print(log.read_text(encoding="utf-8"), end="")

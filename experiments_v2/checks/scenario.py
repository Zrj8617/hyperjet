"""规则对照的确定性调度、配对与实际计量检查。"""

from dataclasses import replace
from time import perf_counter
import math
import json
import tempfile
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.contracts import Snapshot
from environment_v2.workload.dag_generator import DAG
from experiments_v2.runs import scenario as run
from experiments_v2.runs.readings import ScenarioReadings, TrafficRuntime
from methods_v2.baselines.policies import choose_backlog


def check_order():
    """两条 DAG 穿插，第一条有两个出口，较早出口的回传决定胜者。"""
    dag = DAG(0, 0, 0., 3, [(0, 1), (0, 2)], np.ones(3), np.array([1., 2., 3.]),
              np.ones(3), np.array([0, 1, 1]), 5.)
    other = replace(dag, id=1, ue_id=1, num_tasks=1, edges=[])
    snap = Snapshot(0, np.zeros((2, 3)), np.zeros((2, 3)), [dag, other], np.array([0, 1]),
                    np.ones((2, 2), bool), np.ones((2, 2), bool),
                    {0: (None, 0, 1), 1: (None, 1, 0)}, np.array([4., 5.]),
                    np.array([.5, 1.]), np.zeros(2), np.zeros(2))
    ers = Mock()
    ers.rank_tasks.return_value = {(0, 0): 5., (1, 0): 4., (0, 1): 3., (0, 2): 3.}
    ers.upload_duration.return_value = ers.predecessor_duration.return_value = 0.
    ers.compute_duration.side_effect = lambda cycles, node: 10. if node is None else 1.
    ers.return_duration.side_effect = lambda frame, ue, node, bits: (
        6. if node == 0 and bits == 2 else 1.5 if node == 1 and bits == 2 else 0.)
    scores = {}
    b = choose_backlog(snap, ers, scope="B", trials=scores)
    assert ers.rank_tasks.call_count == 1
    assert scores == {0: {0: 8.5, 1: 4.5}, 1: {1: 3., 0: 1.5}}, scores
    assert b == [((0, 0), 1), ((1, 0), 0), ((0, 1), 1), ((0, 2), 1)], b
    a = choose_backlog(snap, ers, scope="A")
    assert [node for _, node in a] == [0, 1, 0, 0], a
    assert [key for key, _ in a] == [key for key, _ in b]
    np.testing.assert_equal(snap.uav_cpu_backlog_s, [.5, 1.])
    np.testing.assert_equal(snap.ue_cpu_backlog_s, [4., 5.])
    print("multi_sink A", a, "B", b, "scores", scores, "single_rank=True")
    ers.return_duration.side_effect = None
    ers.return_duration.return_value = 0.
    snap.uav_cpu_backlog_s[:] = 0
    scores = {}
    b = choose_backlog(snap, ers, scope="B", trials=scores)
    assert b[0][1] == 0 and scores[1] == {1: 1., 0: 2.}, (b, scores)
    # 同一 UAV 穿插争用，首条试排时能用 UAV，正式轮到末节点时改选 UE。
    snap.candidates[1] = (None, 0)
    snap.ue_cpu_backlog_s[0] = 2.2
    ers.compute_duration.side_effect = lambda cycles, node: 1. if node is not None else 1.3
    b = choose_backlog(snap, ers, scope="B", trials=scores)
    assert scores[0] == {0: 3., 1: 3.} and b[-1][1] is None, (scores, b)
    print("tie_redecision", b, scores)


def check_pairing(configs):
    """六组各走八步，按各自旧任务重算 ERS，核对同飞行的配对帧。"""
    pairing = run.Pairing()
    summary = {}
    for group, config in configs.items():
        _, flight, scope = run.MATRIX[group]
        sim = run.ScenarioSimulator(config)
        snap = sim.reset(101, 0)
        ers = run.ERS(sim.router, config)
        rng = np.random.default_rng([101, 0, 101])
        targets = run.plan_grid(snap, config) if flight == "grid" else None
        metrics = run.EpisodeMetrics(config.scheduling)
        segments = run.FlightStats(config, sim.region.centers, sim.region.radius_m)
        readings = ScenarioReadings(config, scope)
        elapsed = 0.
        for slot in range(8):
            before = replace(snap, uav_positions=snap.uav_positions.copy(), ue_positions=snap.ue_positions.copy())
            ranks = ers.rank_tasks(before)
            scores = {}
            start = perf_counter()
            chosen = choose_backlog(snap, ers, scope=scope, trials=scores)
            assert [key for key, _ in chosen] == sorted(ranks, key=lambda key: (-ranks[key], key))
            actions = (run.fly_to(snap, targets, config) if flight == "grid"
                       else run.follow_users(snap, config, rng))
            readings.observe(before, sim.runtime, targets, sim.region, scores, 0., chosen)
            assert readings.steps[-1]["remaining_s"] == {d.id: d.deadline_time_s - slot for d in before.old_dags}
            result, snap = sim.step(actions, chosen)
            pairing.compare(group, before, sim.region.centers, chosen, sim.uav.positions)
            metrics.add(before, result, chosen)
            segments.add(before, actions, sim.uav.positions)
            for record in sim.runtime.completed + sim.runtime.expired:
                readings.record(record, sim.runtime)
            elapsed += perf_counter() - start
        assert metrics.offers == metrics.completed + metrics.timed_out + len(sim.runtime.dag_runtimes)
        assert metrics.invalid == 0 and (readings.trials > 0) == (scope == "B")
        summary[group] = dict(flight_segments=segments.report())
        print(group, flight, scope, "steps=8", "offers", metrics.offers, "old", metrics.coverage["old_dags"],
              "trials", readings.trials, "elapsed_s", round(elapsed, 3))
    assert len(pairing.common) == 8 and len(pairing.flights) == 16
    return summary


def check_outcomes(config):
    """合成四类覆盖和未决，交叉核对九项同 DAG、同 UE 配对。"""
    pairing = run.Pairing()
    count = 0
    for group, (_, flight, scope) in run.MATRIX.items():
        r = ScenarioReadings(config, scope)
        r.arrived = 17
        r.records = {i: dict(ue=i, hotspot=i % 2, covered=i % 2 == 1 if flight == "grid" else i >= 2,
                             status="pending" if i == 3 else "completed" if flight == "follow" else "timed_out",
                             arrival_s=0., settled_s=None if i == 3 else 3.) for i in range(4)}
        pairing.close(group, r)
        count += len(r.pairs)
        if flight == "follow":
            assert all(p["grid"]["offers"] == p["follow"]["offers"] == 1 for p in r.splits.values())
            pair = r.pairs["follow-grid"]
            assert pair["dags"] == {"timed_out_to_completed": 3, "pending": 1}
            assert sum(u["after"] - u["before"] for u in pair["users"]["all"]) == 3
    assert count == 9 and not pairing.outcomes
    print("T=17 four coverage sets=1,1,1,1; paired outcomes", count)


def check_runtime(config):
    """部分执行、首次覆盖和共享前驱中继计量。"""
    sim = run.ScenarioSimulator(config)
    snap = sim.reset(7, 1)
    ue = np.zeros((1, 3))
    uav = np.array([[0., 0., 100.], [280., 0., 100.], [-280., 0., 100.]])
    runtime = TrafficRuntime(config, sim.router, ue, uav)
    dag = DAG(0, 0, 0., 4, [(0, 1), (0, 2)], np.full(4, 3e5), np.full(4, 4e5),
              np.array([1e8, 1e9, 1e8, 1e8]), np.array([0, 1, 1, 0]), 3.)
    runtime.admit([(dag, 0)], [((0, i), None) for i in range(4)])
    r = ScenarioReadings(config, "A")
    r.offers[0] = dict(manager=0, hotspot=1, demand_cycles=dag.cpu_cycles.sum())
    for t in (1, 2):
        runtime.advance(t)
        old, tasks, data = runtime.get_progress()
        frame = replace(snap, slot=t, ue_positions=ue, uav_positions=uav, new_dags=[],
                        candidates={0: (None, 0, 1, 2)}, old_dags=old, tasks=tasks, data=data,
                        coverage=np.ones((1, 3), bool), ue_cpu_backlog_s=np.zeros(1),
                        uav_cpu_backlog_s=np.zeros(3), ue_tx_backlog_bits=np.zeros(1), uav_tx_backlog_bits=np.zeros(3))
        plan = [((0, i), None) for i in frame.decisions[0]]
        r.observe(frame, runtime, None, sim.region, {}, 0., plan)
    runtime.advance(3.)
    r.record(runtime.expired[0], runtime)
    row = r.records[0]
    first = row["opportunity"]
    assert row["ue_cycles"] == 6e8 and first["slot"] == 1 and first["remaining_s"] == 2.
    assert first["nodes"] == 2 and first["predecessor_bits"] == 4e5, first
    print("partial UE", row["ue_cycles"], first)
    dag = replace(dag, num_tasks=3, deadline_time_s=5.)
    runtime = TrafficRuntime(config, sim.router, ue, uav)
    runtime.admit([(dag, 0)], [((0, i), node) for i, node in enumerate((1, 2, 2))])
    runtime.advance(200.)
    r = ScenarioReadings(config, "C")
    r.covered.add(0)
    r.offers[0] = dict(manager=0, hotspot=1, demand_cycles=dag.cpu_cycles.sum(), candidates=(None, 0, 1, 2))
    r.record(runtime.completed[0], runtime)
    cross = r.traffic["cross_uav"]
    assert r.records[0]["started_uavs"] == [1, 2] and r.coop["cross_edges"] == 2
    assert cross["jobs"] == 2 and cross["sent_bits"] == 8e5, cross
    assert r.traffic["air_to_air/predecessor/forwarded"]["jobs"] == 1
    print("relay=0 computing=[1,2] two logical edges one path", cross)
    metrics = run.EpisodeMetrics(config.scheduling)
    metrics.offers = metrics.covered_offers = metrics.early_offers = 1
    metrics.completed = metrics.covered_completed = metrics.early_completed = 1
    metrics.covered_tasks = metrics.task_neighbor = 3
    metrics.delay_s = metrics.covered_delay_s = metrics.early_delay_s = runtime.completed[0].finish_time_s
    metrics.completed_delay_s = metrics.delay_s
    for k in metrics.energy:
        if k != "flight_energy_j":
            metrics.energy[k] = getattr(runtime, k)
    metrics.coverage.update(offers=1, covered_offers=1, old_dags=0, covered_old=0,
                            all_dags=1, covered_all=1, user_count=1, covered_users=1)
    r.steps.append(dict(slot=0, **metrics.coverage))
    segments = run.FlightStats(config, sim.region.centers, sim.region.radius_m)
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as temp:
        r.finish(runtime, metrics, Path(temp) / "rates.npz")
        report = run.summarize_scenario([(metrics, segments, r)])
        json.dumps(report, allow_nan=False)
        assert report["traffic"]["cross_uav"]["jobs"] == 2
        print("weighted air rates", report["links"]["air_to_air"])


def main():
    """只运行合成样例与短配对，检查矩阵和汇总。"""
    for obj in (run, run.Simulator, run.ERS, choose_backlog, ScenarioReadings, run.EpisodeMetrics):
        path = Path(sys.modules[getattr(obj, "__module__", obj.__name__)].__file__).resolve()
        assert path.is_relative_to(ROOT)
        print("import", path)
    configs = run.load_configs()
    for g, cfg in configs.items():
        assert cfg.channel.min_received_power_dbm == run.MATRIX[g][0]
        print(g, run.MATRIX[g])
    assert list(configs) == ["01", "02", "03", "04", "05", "06"]
    assert list(run.MATRIX.values()) == [(-83, f, p) for f in ("grid", "follow") for p in "ABC"]
    assert run.SEEDS == (101, 102, 103) and run.EPISODES == range(10) and len(run.PAIRS) == 30
    assert run.STEPS == 200
    check_order()
    summary = check_pairing(configs)
    check_outcomes(configs["01"])
    check_runtime(configs["01"])
    rows = {(s, e, g): dict(offers=100+e, completed=int(g), total_delay_s=3.*int(g))
            for s, e in run.PAIRS for g in configs}
    scores, pairs = run.differences(rows)
    assert set(scores) == {"02-01", "03-02", "03-01", "05-04", "06-05", "06-04",
                           "04-01", "05-02", "06-03"} and len(pairs) == 270
    for report in scores.values():
        gap = int(report["left"]) - int(report["right"])
        assert math.isclose(report["on_time_pp"]["pooled"], 100 * gap / 104.5)
        assert math.isclose(report["delay_s"]["pooled"], 3 * gap / 104.5)
        assert set(report["on_time_pp"]["by_seed"]) == set(run.SEEDS)
    output = ROOT / "output/checks/scenario"
    output.mkdir(parents=True, exist_ok=True)
    run.write_json(output / "summary.json", dict(policies=summary, contrasts=scores))
    run.write_csv(output / "pairs.csv", pairs)
    run.plot_segments(output, summary, run.MATRIX)
    print("contrasts", len(scores), "paired rows", len(pairs), "checks passed")


if __name__ == "__main__":
    main()

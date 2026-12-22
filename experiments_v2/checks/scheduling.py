"""检查首次选机、共享带宽、原批配对和四组同步重采样。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.communication.channel_model import LinkType
from environment_v2.communication.routing import Hop
from environment_v2.contracts import Snapshot
from environment_v2.runtime.channel_queue import TransferJob
from environment_v2.runtime.communication_resources import allocate_transfers
from environment_v2.workload.dag_generator import DAG
from experiments_v2.checks.scenario import check_order
from experiments_v2.runs import scenario, scheduling
from methods_v2.baselines.policies import choose_backlog


def check_lock():
    """首选 UE 不锁，UAV 0 可锁，穿插后仍可选 UE。"""
    def dag(i, inputs):
        n = len(inputs)
        return DAG(i, i, 0., n, [], np.array(inputs), np.ones(n), np.ones(n), np.zeros(n, int), 5.)

    snap = Snapshot(0, np.zeros((2, 3)), np.zeros((2, 3)), [dag(0, [1, 2, 3, 4]), dag(1, [5, 6])],
                    np.array([0, 1]), np.ones((2, 2), bool), np.ones((2, 2), bool),
                    {0: (None, 0, 1), 1: (None, 1, 0)}, np.array([0., 10.]), np.zeros(2),
                    np.zeros(2), np.zeros(2))
    ers = Mock()
    order = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (0, 3)]
    ers.rank_tasks.return_value = {k: 6-i for i, k in enumerate(order)}
    ers.compute_duration.return_value = 1.
    ers.return_duration.return_value = 0.
    times = {1: (8, 8), 2: (0, 8), 3: (8, 8), 4: (1.5, 0), 5: (8, 0), 6: (0, 3)}
    ers.upload_duration.side_effect = lambda s, ue, node, bits: 0. if node is None else times[bits][node]
    for scope, expected in [("B0", [None, 1, 0, 1, None, 0]), ("C", [None, 1, 0, 0, None, 1])]:
        trials = {}
        result = choose_backlog(snap, ers, scope=scope, trials=trials)
        assert result == list(zip(order, expected)) and not trials, (scope, result)
        assert snap.candidates == {0: (None, 0, 1), 1: (None, 1, 0)}
        print(scope, result, "trials=0")
    check_order()


def check_frames(configs, source, starts):
    """短检查只走新增组首步，原组帧仅读取。"""
    pair = scheduling.Pairing(source, starts, 101, 0)
    times = {}
    for g, config in configs.items():
        sim = scenario.ScenarioSimulator(config)
        snap = sim.reset(101, 0)
        before = replace(snap, uav_positions=snap.uav_positions.copy(), ue_positions=snap.ue_positions.copy())
        ers = scenario.ERS(sim.router, config)
        _, flight, scope = scheduling.MATRIX[g]
        rng = np.random.default_rng(np.random.SeedSequence([101, 0, 101]))
        actions = (scenario.fly_to(snap, scenario.plan_grid(snap, config), config)
                   if flight == "grid" else scenario.follow_users(snap, config, rng))
        scores = {}
        placements = choose_backlog(snap, ers, scope=scope, trials=scores)
        assert bool(scores) == (scope == "B")
        if scope != "C":
            for dag in snap.candidates:
                assert len({node for (d, _), node in placements if d == dag and node is not None}) <= 1
        result, _ = sim.step(actions, placements)
        assert result.invalid_placements == 0
        pair.compare(g, before, sim.region.centers, placements, sim.uav.positions)
        # 固定几何的两条有向跳，从真实运行时取信道模型。
        hops = [Hop(i, 1-i, LinkType.AIR_TO_AIR) for i in range(2)]
        active = {h: TransferJob(i, h, 1e6, 1e-8) for i, h in enumerate(hops)}
        allocate_transfers(active, sim.runtime.channel_model, .1, 1., 0.)
        hz = 20e6 if g in ("19", "20") else 30e6
        assert all(job.bandwidth_hz == hz / 2 for job in active.values())
        pos = np.array([[0., 0., 100.], [100., 0., 100.]])
        times[g] = ers.router.transfer_duration_s(hops[0], 1e6, before.ue_positions, pos)
        print("paired", g, flight, scope, "per_hop_hz", hz/2, "reference_s", times[g])
    assert times["21"] == times["22"] == times["23"] == times["24"] < times["19"] == times["20"]


def check_differences(source, rows):
    """用不等分母的合成计数独立核对交互项及分位数。"""
    specs = list(scheduling.comparisons())
    data = dict(rows)
    for i, (s, e) in enumerate(scenario.PAIRS):
        for g in scheduling.MATRIX:
            value = (i * int(g) + 7) % 73
            data[s, e, g] = dict(offers=100+i, completed=value, total_delay_s=2*value+1.)
    results, records = scenario.differences(data, specs)
    assert len(results) == 16 and len(records) == 480
    assert set(results) == set(("19-07 08-19 09-19 21-08 22-09 22-21 (22-21)-(09-08) 09-08 "
                            "20-10 11-20 12-20 23-11 24-12 24-23 (24-23)-(12-11) 12-11").split())
    previous = json.loads((source / "pairs.json").read_text())["contrasts"]
    index = np.random.default_rng(1217).choice(30, (10000, 30), replace=True)
    for unit, field, scale in [("on_time_pp", "completed", 100.), ("delay_s", "total_delay_s", 1.)]:
        for c, b, old_c, old_b in [("22", "21", "09", "08"), ("24", "23", "12", "11")]:
            name = f"({c}-{b})-({old_c}-{old_b})"
            def rates(group):
                entries = [data[s, e, group] for s, e in scenario.PAIRS]
                num = np.array([r[field] for r in entries])
                den = np.array([r["offers"] for r in entries])
                return num[index].sum(1) / den[index].sum(1)
            delta = ((rates(c) - rates(b)) - (rates(old_c) - rates(old_b))) * scale
            np.testing.assert_allclose(results[name][unit]["ci95"], np.quantile(delta, [.025, .975]))
            ref = f"{old_c}-{old_b}"
            # JSON 中分种子键是字符串，先按相同落盘类型比对整份读数。
            actual = json.loads(json.dumps(results[ref][unit]))
            assert actual == previous[ref][unit], (ref, unit, actual, previous[ref][unit])
    print("14 contrasts + 2 references, 480 paired differences, joint draws=10000, original intervals matched")


def main():
    """只做确定性样例、短帧和已有记录检查。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    source = parser.parse_args().reference.resolve()
    for obj in (scenario, scheduling, scenario.ERS, scenario.Simulator, scenario.ScenarioReadings,
                scenario.EpisodeMetrics, choose_backlog, allocate_transfers):
        path = Path(sys.modules[getattr(obj, "__module__", obj.__name__)].__file__).resolve()
        assert path.is_relative_to(ROOT)
        print("import", path)
    configs = scheduling.load_configs(source)
    rows, starts = scheduling.read_reference(source)
    print("previous episodes", len(rows), "pairs", len(starts), "T", min(starts.values()), max(starts.values()))
    check_lock()
    check_frames(configs, source, starts)
    check_differences(source, rows)
    print("checks passed")


if __name__ == "__main__":
    main()

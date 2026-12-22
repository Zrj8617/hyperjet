"""短配对验收三套地图、网格到位、调度权限和离线统计。"""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from experiments_v2.runs import coverage as cov, scenario as run
from experiments_v2.checks.scenario import check_order
from environment_v2.communication.channel_model import ChannelModel


def check_map(source, side):
    """六组同局短配对至网格首次到位，核对真实位置与覆盖人数。"""
    matrix, configs = cov.load_map(source, side)
    pairing = cov.Pairing(matrix, 101, 0)
    cfg = configs["01"]
    dims = (cfg.region.side_length_m, cfg.region.hotspot_radius_m, cfg.channel.air_range_m,
            cfg.channel.min_received_power_dbm)
    assert dims == {600: (600, 90, 300, -76), 800: (800, 120, 400, -84),
                    850: (850, 127.5, 425, -84)}[side]
    print("config", dims)
    start = None
    for g, (_, flight, scope) in matrix.items():
        sim = run.ScenarioSimulator(cfg)
        snap = sim.reset(101, 0)
        targets = run.plan_grid(snap, cfg)
        ers = run.ERS(sim.router, cfg)
        rng = np.random.default_rng(np.random.SeedSequence([101, 0, 101]))
        totals = np.zeros(3, dtype=int)
        for t in range(90):
            if flight == "grid" and np.allclose(snap.uav_positions[:, :2], targets, atol=1e-9, rtol=0):
                cov.check_grid(snap.uav_positions, snap.uav_adjacency, side)
                if start is None:
                    start = t
                assert t == start
            before = replace(snap, uav_positions=snap.uav_positions.copy(), ue_positions=snap.ue_positions.copy())
            cpu = snap.uav_cpu_backlog_s.copy(), snap.ue_cpu_backlog_s.copy()
            trials = {}
            placements = run.choose_backlog(snap, ers, scope=scope, trials=trials)
            np.testing.assert_equal(cpu[0], snap.uav_cpu_backlog_s)
            np.testing.assert_equal(cpu[1], snap.ue_cpu_backlog_s)
            if scope == "B":
                assert set(trials) == set(snap.candidates)
                for i, scores in trials.items():
                    assert tuple(scores) == snap.candidates[i][1:]
            else:
                assert not trials
            for (i, j), v in placements:
                if v is not None:
                    assert v in snap.candidates[i]
                    if scope == "A":
                        assert v == snap.candidates[i][1]
                    if scope == "B":
                        assert v == min(trials[i], key=trials[i].get)
            users = snap.coverage.any(axis=1)
            assert sum(users[d.ue_id] for d in snap.new_dags) == len(snap.candidates)
            totals += [int(users.sum()), len(snap.candidates), len(snap.new_dags)]
            actions = run.fly_to(snap, targets, cfg) if flight == "grid" else run.follow_users(snap, cfg, rng)
            result, snap = sim.step(actions, placements)
            assert not result.invalid_placements
            pairing.compare(g, before, sim.region.centers, placements, sim.uav.positions)
            if t == start:
                break
        assert start is not None and t == start
        print(side, g, "T", start, "users/covered arrivals/offers", totals.tolist())
    assert len(pairing.flights) == 2*(start+1)
    print("targets", targets.tolist(), "edges=8")
    return start


def main():
    """复核短样本、历史字段、分母差异及绘图路径。"""
    source = Path(sys.argv[1])
    dest = Path(sys.argv[2])
    dest.mkdir()
    for obj in (ChannelModel, run.ERS, run.choose_backlog, run.ScenarioSimulator, cov.load_map):
        path = Path(sys.modules[obj.__module__].__file__).resolve()
        print("import", path)
        assert path.is_relative_to(run.ROOT)
    check_order()
    rows, _ = cov.scheduling.read_reference(source)
    pairs = [(101, 0), (101, 1)]
    sample = cov.read_map(source, source, 0, rows, pairs)
    cov.export_map(dest, 0, sample, pairs)
    from experiments_v2.runs.plot import plot_users
    figures = dest / "figures/summary"
    figures.mkdir(parents=True)
    (figures / "plot_summary.json").write_text("{}")
    plot_users(dest)
    assert (figures / "users.png").stat().st_size > 0
    synthetic = {g: {p: q.copy() for p, q in group.items()} for g, group in sample[1].items()}
    for g in synthetic:
        for p in pairs:
            synthetic[g][p]["offers"] += 10
    cov.contrasts({0: sample, 600: (sample[0], synthetic, [])}, dest, pairs)
    import csv
    with (dest / "intervals.csv").open(encoding="utf-8-sig") as stream:
        test = next(x for x in csv.DictReader(stream) if x["comparison"] == "600-reference/01"
                    and x["metric"] == "on_time_pp")
    total = cov.merge(sample[1]["01"].values())
    n = total["offers"]
    assert np.isclose(float(test["pooled"]), 100*total["completed"]*(1/(n+20)-1/n))
    print("unequal denominators", n, n+20, test["pooled"])
    starts = {side: check_map(source, side) for side in cov.MAPS}
    print("paired checks passed", starts)


if __name__ == "__main__":
    main()

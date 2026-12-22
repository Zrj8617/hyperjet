"""跨时隙改派下两种飞行与三种计算范围的配对规则对照。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.settings import load_settings
from environment_v2.simulator import Simulator
from experiments_v2.runs.calibration import STEPS, write_json
from experiments_v2.runs.metrics import EpisodeMetrics, FlightStats
from experiments_v2.runs.readings import (
    ScenarioReadings, TrafficRuntime, pair_outcomes, split_coverage, summarize_scenario,
)
from methods_v2.baselines.policies import choose_backlog, fly_to, follow_users, plan_grid
from methods_v2.ers import ERS


SEEDS = (101, 102, 103)
EPISODES = range(10)
PAIRS = list(product(SEEDS, EPISODES))
MATRIX = {f"{i:02}": (-83, flight, scope)
          for i, (flight, scope) in enumerate(product(("grid", "follow"), "ABC"), 1)}
BOOTSTRAP = dict(seed=1217, draws=10000, percentiles=[2.5, 97.5], unit="seed_episode")


def load_configs():
    """六组共享当前环境配置，组号只区分飞行规则和计算范围。"""
    base = load_settings(ROOT / "config")
    s = base.scheduling
    r = base.region
    assert (r.side_length_m, r.min_hotspots, r.max_hotspots, r.hotspot_radius_m) == (800, 3, 3, 120)
    assert (base.uav.count, base.user.count, base.user.stationary) == (5, 60, False)
    assert base.channel.air_range_m == 400
    assert {d for d, _, _ in MATRIX.values()} == {base.channel.min_received_power_dbm}
    assert (base.dag.min_cycles, base.dag.max_cycles, base.channel.total_bandwidth_hz) == (1.2e9, 1.8e9, 20e6)
    assert (s.episode_slots, s.slot_duration_s, s.min_deadline_s, s.max_deadline_s, s.result_return) == (200, 1, 3, 5, True)
    return dict.fromkeys(MATRIX, base)


class ScenarioSimulator(Simulator):
    """只增加发送区间计量。"""

    runtime_class = TrafficRuntime


class Pairing:
    """跨组对齐外生样本，同一飞行规则再对齐轨迹、覆盖和新节点排序。"""

    matrix = MATRIX

    def __init__(self):
        self.common = {}
        self.grid = {}
        self.flights = {}
        self.outcomes = {}
        self.schedules = {}
        self.arrived = None

    def compare(self, group, snap, centers, placements, after):
        """对齐共同外生量和新到达，旧节点按各自步首状态核对。"""
        dbm, flight, scope = self.matrix[group]
        slot = snap.slot
        frame = dict(ue=snap.ue_positions.tolist(), centers=centers.tolist(),
                     initial=snap.uav_positions.tolist() if slot == 0 else None,
                     dags=[(d.id, d.ue_id, d.arrival_time_s, d.deadline_time_s, d.num_tasks,
                            d.edges, d.levels.tolist(), d.cpu_cycles.tolist(),
                            d.input_bits.tolist(), d.output_bits.tolist()) for d in snap.new_dags])
        expected = self.common.setdefault(slot, frame)
        for key in frame:
            assert frame[key] == expected[key], (group, slot, key)
        ids = {d.id for d in snap.new_dags}
        keys = [key for key, _ in placements]
        expected_keys = {(k, i) for k, nodes in snap.decisions.items() for i in nodes}
        assert len(keys) == len(expected_keys) and set(keys) == expected_keys
        state = dict(uav=snap.uav_positions.tolist(), after=after.tolist(),
                     coverage=snap.coverage.tolist(), managers=snap.manager_uav.tolist(),
                     adjacency=snap.uav_adjacency.tolist(),
                     candidates={k: v for k, v in snap.candidates.items() if k in ids},
                     order=[key for key in keys if key[0] in ids])
        if flight == "grid":
            path = (state["uav"], state["after"])
            assert self.grid.setdefault(slot, path) == path, (group, slot, "grid")
        self.check_flight(group, slot, state)

    def check_flight(self, group, slot, state):
        """同门限、同飞行核对物理帧和新节点的相对顺序。"""
        dbm, flight, scope = self.matrix[group]
        if scope == "A":
            self.flights[dbm, flight, slot] = state
        else:
            reference = self.flights[dbm, flight, slot]
            for key in state:
                assert state[key] == reference[key], (group, slot, key)

    def save(self, path):
        """保存同局共同样本与各飞行组合的配对帧。"""
        assert len(self.flights) == len({(d, f) for d, f, _ in self.matrix.values()}) * STEPS
        save_detail(path, dict(common=self.common,
                               flights={f"{d}/{f}/{t}": v for (d, f, t), v in self.flights.items()}))

    def close(self, group, readings):
        """核对网格 T，按同门限同调度拆分两种飞行的到达覆盖。"""
        dbm, flight, scope = self.matrix[group]
        for (limit, rule, previous), records in self.schedules.items():
            if (limit, rule) == (dbm, flight):
                readings.pairs[f"{scope}-{previous}"] = pair_outcomes(
                    records, readings.records, readings.settings.user.count)
        self.schedules[dbm, flight, scope] = readings.records
        if flight == "grid":
            if self.arrived is None:
                self.arrived = readings.arrived
            assert self.arrived is not None and self.arrived == readings.arrived, group
            self.outcomes[dbm, scope] = readings.records
        else:
            assert self.arrived == readings.arrived, group
            grid = self.outcomes.pop((dbm, scope))
            readings.splits = split_coverage(grid, readings.records)
            readings.pairs["follow-grid"] = pair_outcomes(
                grid, readings.records, readings.settings.user.count, same_flight=False)


def save_detail(path, data):
    """紧凑保存逐步与逐任务记录。"""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))


def run_episode(settings, seed, episode, group, pairing, directory):
    """只根据本局当前快照决策，配对资料仅供事后统计。"""
    dbm, flight, scope = pairing.matrix[group]
    simulator = ScenarioSimulator(settings)
    snap = simulator.reset(seed, episode)
    runtime = simulator.runtime
    ers = ERS(simulator.router, settings)
    rng = np.random.default_rng(np.random.SeedSequence([seed, episode, 101]))
    targets = plan_grid(snap, settings) if flight == "grid" else None
    metrics = EpisodeMetrics(settings.scheduling)
    segments = FlightStats(settings, simulator.region.centers, simulator.region.radius_m)
    readings = ScenarioReadings(settings, scope)
    if flight == "follow":
        readings.arrived = pairing.arrived
    start = perf_counter()
    for slot in range(STEPS):
        assert snap.slot == slot
        before = replace(snap, uav_positions=snap.uav_positions.copy(), ue_positions=snap.ue_positions.copy())
        scores = {}
        t = perf_counter()
        placements = choose_backlog(snap, ers, scope=scope, trials=scores)
        elapsed = perf_counter() - t
        actions = fly_to(snap, targets, settings) if flight == "grid" else follow_users(snap, settings, rng)
        readings.observe(before, runtime, targets, simulator.region, scores, elapsed, placements)
        result, snap = simulator.step(actions, placements)
        assert result.done == (slot == STEPS - 1) == (snap is None), slot
        pairing.compare(group, before, simulator.region.centers, placements, simulator.uav.positions)
        metrics.add(before, result, placements)
        readings.steps[-1].update(metrics.step)
        segments.add(before, actions, simulator.uav.positions)
        for record in runtime.completed + runtime.expired:
            readings.record(record, runtime)
        if (slot + 1) % 50 == 0:
            print(f"seed={seed} ep={episode} group={group} steps={slot+1} offers={metrics.offers} "
                  f"elapsed={perf_counter()-start:.2f}s trials={readings.trials}", flush=True)
    for record in runtime.dag_runtimes.values():
        readings.record(record, runtime)
    name = f"group{group}-ep{episode}"
    readings.finish(runtime, metrics, directory / (name + ".npz"))
    pairing.close(group, readings)
    save_detail(directory / (name + ".json"), dict(
        seed=seed, episode=episode, group=group, grid_start_s=readings.arrived,
        targets=targets.tolist() if targets is not None else None, hotspot_order=readings.order,
        pairs=readings.pairs, steps=readings.steps, active_ids=list(runtime.dag_runtimes), dags=list(readings.records.values()),
        segments={k: v.tolist() for k, v in segments.counts.items()}))
    readings.records = {}
    readings.steps.clear()
    readings.covered.clear()
    readings.opportunities.clear()
    return metrics, segments, readings


def run_seed(seed, configs, output, make_pair=None):
    """每路独立写入该种子全部配对局。"""
    folder = output / f"seed{seed}"
    directory = folder / "details"
    directory.mkdir(parents=True)
    print(f"worker pid={os.getpid()} seed={seed}", flush=True)
    items = {}
    with (folder / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        for episode in EPISODES:
            pairing = make_pair(seed, episode) if make_pair else Pairing()
            for group, settings in configs.items():
                tag = f"seed={seed} ep={episode} group={group}"
                print(f"start {tag} {pairing.matrix[group]} Hz={settings.channel.total_bandwidth_hz}", flush=True)
                start = perf_counter()
                try:
                    item = run_episode(settings, seed, episode, group, pairing, directory)
                    report = summarize_scenario([item])
                    row = dict(kind=getattr(pairing, "kind", "scheduling" if make_pair else "scenario"), seed=seed, episode=episode, group=group,
                               elapsed_s=perf_counter() - start, **report)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                except Exception as exc:
                    exc.add_note(tag)
                    raise
                items[seed, episode, group] = item
                print(f"done {tag} elapsed={row['elapsed_s']:.2f}s seed_finished={len(items)}/{len(configs)*len(EPISODES)} "
                      f"seed_steps={len(items)*STEPS} T={pairing.arrived} trials={row['trials']}", flush=True)
            assert not pairing.outcomes and len(pairing.common) == STEPS, (seed, episode)
            pairing.save(directory / f"paired-ep{episode}.json")
            print(f"paired seed={seed} ep={episode} groups={min(configs)}..{max(configs)} "
                  f"pairs={episode+1}/{len(EPISODES)}", flush=True)
    return items


def comparisons():
    """分别比较三种计算范围，再按相同范围比较两种飞行。"""
    lookup = {spec: g for g, spec in MATRIX.items()}
    for left, (dbm, flight, scope) in MATRIX.items():
        for previous in {"A": (), "B": ("A",), "C": ("B", "A")}[scope]:
            yield f"{scope}-{previous}", left, lookup[dbm, flight, previous]
        if flight == "follow":
            yield "follow-grid", left, lookup[dbm, "grid", scope]


def differences(rows, contrasts=None):
    """同次重抽完整配对回合，合并分母后左减右。"""
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    indices = rng.integers(len(PAIRS), size=(BOOTSTRAP["draws"], len(PAIRS)))
    results, details = {}, []
    contrasts = list(comparisons()) if contrasts is None else contrasts
    for contrast, left, right, *base in contrasts:
        groups = (left, right, *base)
        if base:
            left, right = f"({left}-{right})", f"({base[0]}-{base[1]})"
        name = f"{left}-{right}"
        report = dict(contrast=contrast, left=left, right=right)
        pairs = [dict(**report, seed=s, episode=e) for s, e in PAIRS]

        def values(group, field):
            return np.array([rows[s, e, group][field] for s, e in PAIRS], dtype=float)

        for field, unit, scale in (("completed", "on_time_pp", 100), ("total_delay_s", "delay_s", 1)):
            data = [(values(g, field), values(g, "offers")) for g in groups]

            def evaluate(rates):
                delta = rates[0] - rates[1]
                if base:
                    delta = delta - (rates[2] - rates[3])
                return scale * delta

            delta = evaluate([a / n for a, n in data])
            for pair, change in zip(pairs, delta):
                pair[unit] = float(change)

            def pooled(index):
                # 交互差的四组共用同一份配对索引，逐组重新合并分母。
                return evaluate([a[index].sum(axis=-1) / n[index].sum(axis=-1) for a, n in data])

            def describe(index):
                x = delta[index]
                return dict(pooled=float(pooled(index)), mean=float(x.mean()), std=float(x.std(ddof=0)),
                            positive=int((x > 0).sum()), negative=int((x < 0).sum()), tied=int((x == 0).sum()))

            report[unit] = dict(**describe(slice(None)), ddof=0,
                                ci95=np.percentile(pooled(indices), BOOTSTRAP["percentiles"]).tolist(),
                                by_seed={s: describe([i for i, (key, _) in enumerate(PAIRS) if key == s])
                                         for s in SEEDS})
        report["episodes"] = pairs
        results[name] = report
        details.extend(pairs)
    count = len(contrasts)
    assert len(results) == count and len(details) == count * len(PAIRS)
    return results, details


def write_csv(path, rows):
    """展开嵌套字段，保留所有行出现的列。"""
    def flatten(row, prefix=""):
        for k, v in row.items():
            key = prefix + str(k)
            if isinstance(v, dict):
                yield from flatten(v, key + ".")
            else:
                yield key, json.dumps(v) if isinstance(v, list) else v

    rows = [dict(flatten(row)) for row in rows]
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def load_rows(output, items, matrix):
    """逐种子核对落盘记录与本批指定组号。"""
    rows = {}
    for seed in SEEDS:
        folder = output / f"seed{seed}"
        with (folder / "metrics.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = (row["seed"], row["episode"], row["group"])
                assert row["seed"] == seed and key not in rows and key in items, key
                assert row["env_steps"] == STEPS and not row["invalid_placements"], key
                assert row["early_pending"] == row["deployed"]["pending"] == 0, key
                assert row["offers"] == row["completed"] + row["timed_out"] + row["pending"], key
                assert (folder / "details" / f"group{key[2]}-ep{key[1]}.json").is_file(), key
                rows[key] = row
    expected = {(s, e, g) for s, e in PAIRS for g in matrix}
    assert rows.keys() == expected, rows.keys() ^ expected
    for s, e in PAIRS:
        assert (output / f"seed{s}/details/paired-ep{e}.json").is_file(), (s, e)
    return rows


def finish_batch(output, items, matrix=MATRIX, contrasts=None, **metadata):
    """核对同局部署和覆盖，汇总连续编号的三档调度组。"""
    rows = load_rows(output, items, matrix)
    count = len(matrix) * len(PAIRS)
    assert len(rows) == count and sum(row["env_steps"] for row in rows.values()) == count * STEPS
    for s, e in PAIRS:
        for g in matrix:
            row = rows[s, e, g]
            ref = rows[s, e, "01"]
            for field in ("offers", "early_offers", "grid_start_s"):
                assert row[field] == ref[field], (s, e, g, field)
            assert row["deployed"]["offers"] == ref["deployed"]["offers"], (s, e, g)
            dbm, flight, scope = matrix[g]
            if scope != "A":
                ref = rows[s, e, f"{int(g)-1:02}"]
                for field in ("covered_offers", "covered_users", "flight_segments", "flight_energy_j"):
                    assert row[field] == ref[field], (s, e, g, field)
            if flight == "follow":
                check_split(rows, s, e, g, f"{int(g)-3:02}")
    export_results(output, items, rows, matrix, differences(rows, contrasts), **metadata)
    return rows


def check_split(rows, s, e, g, grid):
    """核对同调度两种飞行四个覆盖集合的数量与时延。"""
    row = rows[s, e, g]
    for side, group in (("grid", grid), ("follow", g)):
        for field in ("offers", "completed", "pending", "timed_out", "total_delay_s"):
            total = sum(part[side][field] for part in row["flight_sets"].values())
            assert np.isclose(total, rows[s, e, group][field], rtol=1e-10), (s, e, g, field)


def export_results(output, items, rows, matrix, comparison, **metadata):
    """仅汇总本批新增局，跨批信息单独注明。"""
    steps = sum(row["env_steps"] for row in rows.values())
    pooled, by_seed = {}, {}
    for group in matrix:
        pooled[group] = summarize_scenario([items[s, e, group] for s, e in PAIRS])
        assert pooled[group]["episodes"] == 30, group
        for s in SEEDS:
            by_seed.setdefault(s, {})[group] = summarize_scenario([items[s, e, group] for e in EPISODES])
    results, details = comparison
    write_csv(output / "episodes.csv", rows.values())
    write_csv(output / "groups.csv", [dict(group=g, dbm=d, flight=f, scope=p, **pooled[g])
                                      for g, (d, f, p) in matrix.items()])
    write_csv(output / "seeds.csv", [dict(seed=s, group=g, **by_seed[s][g]) for s in SEEDS for g in matrix])
    write_csv(output / "pairs.csv", details)
    write_csv(output / "contrasts.csv", [{k: v for k, v in r.items() if k != "episodes"} for r in results.values()])
    write_json(output / "pairs.json", dict(bootstrap=BOOTSTRAP, contrasts=results, **metadata))
    write_json(output / "summary.json", dict(name=output.name, matrix=matrix, seeds=SEEDS, by_seed=by_seed,
               policies=pooled, completed_episodes=len(rows), env_steps=steps, paired_episodes=len(PAIRS),
               pairing_passed=True, bootstrap=BOOTSTRAP, **metadata))
    print(f"validated {len(rows)} episodes {steps} steps {len(PAIRS)} paired sets "
          f"{len(results)} contrasts", flush=True)
    plot_segments(output, pooled, matrix)


def plot_segments(output, pooled, matrix):
    """同档飞行轨迹核对相同后共用一条线。"""
    figures = output / "figures/summary"
    figures.mkdir(parents=True)
    paths = []
    tracks = {}
    for group, (dbm, flight, _) in matrix.items():
        tracks.setdefault((dbm, flight), []).append(group)
    for (dbm, flight), groups in tracks.items():
        group = groups[0]
        segments = pooled[group]["flight_segments"]
        assert all(pooled[g]["flight_segments"] == segments for g in groups), groups
        path = figures / f"{flight}{dbm}.json"
        write_json(path, dict(name=f"{dbm} dBm {flight} ({','.join(groups)})", source=str(output / "summary.json"),
                              seeds=SEEDS, groups=groups, policies={group: dict(flight_segments=segments)}))
        paths.append(str(path))
    subprocess.run([os.environ.get("PLOT_PYTHON", sys.executable), "-B", str(ROOT / "experiments_v2/runs/plot.py"),
                    "--segments", *paths, "--output", str(figures)], check=True)
    meta = json.loads((figures / "plot_summary.json").read_text(encoding="utf-8"))
    assert meta["segments"] == paths and (figures / "segments.png").stat().st_size > 0
    print("complete segments.png", flush=True)


def main():
    """仅运行固定矩阵，各种子并行，全部成功才合并和绘图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    configs = load_configs()
    items = run_batch(configs, output, MATRIX)
    finish_batch(output, items)


def run_batch(configs, output, matrix, make_pair=None, **metadata):
    """写入真实配置，每个种子独立执行，再统一归并。"""
    folder = output / "config"
    folder.mkdir()
    write_json(folder / "matrix.json", dict(groups=matrix, seeds=SEEDS, episodes=list(EPISODES),
               steps=STEPS, bootstrap=BOOTSTRAP, flight_rng="[seed, episode, 101]", **metadata))
    for g, settings in configs.items():
        dbm, flight, scope = matrix[g]
        write_json(folder / f"group{g}.json", dict(group=g, dbm=dbm, flight=flight, scope=scope,
                   environment={key: asdict(v) for key, v in settings._asdict().items()}))
    write_json(folder / "definitions.json", {
        "old": "热点编号1至3，0为外部。按分区全部到达计每千条。未决单列，已完成前驱按来源去重。",
        "timing": "按到达分组。未决无时延，T 为配对网格首次全到位步首。调度实际耗时含 ERS，独立于仿真。",
        "cpu": "排队分设备累计，前驱等待从到达计至就绪或结算，扣除历史撤队区间。UE 汇总全部，利用率和积压按设备归一。",
        "traffic": "方向/用途互斥。relayed 为中继路径全部跳，forwarded 为转发跳，cross_uav 为跨机前驱，均为子集。",
        "links": "入队至首次活动算排队，开始后非活动算暂停。速率按活动秒加权，npz 各方向两列为 bps 和秒。",
        "backlog": "每步接纳新任务前采样。未选路单列发送端。期末积压为各局期末总和，等待可重叠。",
        "energy": "五项能耗按回合平均。实际周期、秒和比特按总量合并。覆盖拆分在 follow 组两侧同列。",
        "paired": "每组按 seed 再按 episode 排序。左减右，百分点及秒。跨飞行以 grid 为原覆盖，同一飞行按范围配对。",
        "remaining_s": "步首各活动旧 DAG 距原截止的秒数，按 DAG 编号记录。"
    })
    items = {}
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as pool:
        jobs = [pool.submit(run_seed, s, configs, output, make_pair) for s in SEEDS]
        for job in jobs:
            items.update(job.result())
    return items


if __name__ == "__main__":
    main()

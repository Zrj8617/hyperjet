"""按地图独立运行六组配对规则，离线核对覆盖、分流与资源竞争。"""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from functools import partial
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments_v2.runs import scenario as run, scheduling
from experiments_v2.runs.calibration import ratio, write_json
from experiments_v2.runs.readings import merge

# 边长、热点半径、空空距离上限、双向门限。
MAPS = {600: (90, 300, -76), 800: (120, 400, -84), 850: (127.5, 425, -84)}
GROUPS = dict(zip(("01", "02", "03", "04", "05", "06"), scheduling.REFERENCE))
TESTS = [(name, f"{i+a:02}", f"{i+b:02}") for i in (0, 3)
         for name, a, b in (("B-A", 2, 1), ("C-A", 3, 1), ("C-B", 3, 2))]
TESTS += [("follow-grid", f"{i+3:02}", f"{i:02}") for i in (1, 2, 3)]


def load_map(source, side):
    """与原六组逐项核对，仅替换四项设置。"""
    base = scheduling.load_configs(source)["19"]
    radius, limit, dbm = MAPS[side]
    cfg = base._replace(region=replace(base.region, side_length_m=side, hotspot_radius_m=radius),
                        channel=replace(base.channel, air_range_m=limit, min_received_power_dbm=dbm))
    assert cfg.channel.los_loss_db == 1.2
    matrix = {g: (dbm, *scheduling.REFERENCE[ref][1:]) for g, ref in GROUPS.items()}
    return matrix, {g: cfg for g in matrix}


class Pairing(run.Pairing):
    """每张地图在每局单独保存配对轨迹。"""

    kind = "coverage"

    def __init__(self, matrix, seed, episode):
        super().__init__()
        self.matrix = matrix


def load_frame(source, seed, episode):
    """只读外生任务和物理帧。"""
    return json.loads((source / f"seed{seed}/details/paired-ep{episode}.json").read_bytes())


def check_layout(data, ref, side, dbm):
    """记录归一化初始布局和人数，仅同尺寸要求外生量及网格轨迹相同。"""
    first, old = [x["common"]["0"] for x in (data, ref)]
    result = {}
    for k in ("centers", "ue", "initial"):
        a, b = np.asarray(first[k])[:, :2] / side, np.asarray(old[k])[:, :2] / 600
        result[k] = bool(np.allclose(a, b, rtol=0, atol=1e-12))
        result[k + "_error"] = float(np.abs(a - b).max())
    for key, x, radius in (("counts", first, MAPS[side][0]), ("reference_counts", old, 90)):
        dist = np.linalg.norm(np.asarray(x["ue"])[:, None, :2] - x["centers"], axis=2)
        result[key] = (dist <= radius).sum(axis=0).tolist()
    result["same_counts"] = result["counts"] == result["reference_counts"]
    if side == 600:
        assert data["common"] == ref["common"]
        for t in range(run.STEPS):
            for k in ("uav", "after"):
                assert data["flights"][f"{dbm}/grid/{t}"][k] == ref["flights"][f"-84/grid/{t}"][k]
        result["same_common_grid"] = True
    return result


def check_grid(pos, adj, side):
    """核对五机部署目标和实际八条无向边。"""
    targets = np.array([[1, 1], [3, 1], [1, 3], [3, 3], [2, 2]]) * (side / 4)
    xy = np.asarray(pos)[:, :2]
    np.testing.assert_allclose(sorted(xy.tolist()), sorted(targets.tolist()), atol=1e-9, rtol=0)
    assert np.triu(adj, 1).sum() == 8, (side, pos, adj)


def geometry(data, side, dbm, flight, start):
    """步首用户人次与 DAG 到达分开计数，分段和部署窗口各自累加。"""
    periods = defaultdict(Counter)
    tasks = {}
    for t in range(run.STEPS):
        x = data["common"][str(t)]
        y = data["flights"][f"{dbm}/{flight}/{t}"]
        if flight == "grid" and t >= start:
            check_grid(y["uav"], y["adjacency"], side)
        masks = np.asarray(y["coverage"], dtype=bool)
        count = masks.sum(axis=1)
        covered = count > 0
        dist = np.linalg.norm(np.asarray(x["ue"])[:, None, :2] - x["centers"], axis=2)
        inside = (dist <= MAPS[side][0]).any(axis=1)
        a = Counter(steps=1, users=len(count), served=int(covered.sum()), full=int(covered.all()),
                    K=int(count.sum()), multiple=int((count >= 2).sum()), offers=len(x["dags"]),
                    inside_users=int(inside.sum()), inside_served=int((inside & covered).sum()))
        for i, u, at, _, _, edges, _, cycles, *_ in x["dags"]:
            assert at == t
            manager = y["managers"][u]
            c = bool(covered[u])
            tasks[i] = (u, manager, masks[u], cycles, {j for _, j in edges})
            a["inside_offers"] += int(inside[u])
            a["demand"] += sum(cycles)
            if c:
                neighbors = {j for j, ok in enumerate(y["adjacency"][manager]) if ok and j != manager}
                a["covered"] += 1
                a["inside_covered"] += int(inside[u])
                a["covered_demand"] += sum(cycles)
                a["neighbors"] += len(neighbors)
                a["isolated"] += int(not neighbors)
                a["direct"] += sum(int(masks[u, j]) for j in neighbors)
        for k in ("users", "served", "offers", "covered"):
            a["outside_" + k] = a[k] - a["inside_" + k]
        for period in ("all", "pre" if t < start else "post", f"{t//20*20:03}"):
            periods[period].update(a)
    assert periods["all"]["users"] == 12000 and periods["post"]["steps"] == 200-start
    assert periods["all"]["offers"] == len(tasks)
    return periods, tasks


def user_rates(a):
    """合并用户、到达和邻机统计各自的分子分母。"""
    out = dict(a)
    for k in ('covered', 'inside_covered', 'neighbors', 'direct', 'isolated'):
        out[k] = a[k]
    for prefix in ("", "inside_", "outside_"):
        for name, num, den in (("user_rate", "served", "users"), ("dag_rate", "covered", "offers")):
            out[prefix + name] = ratio(a[prefix + num], a[prefix + den])
    out.update(missed=a["users"]-a["served"], missing_rate=ratio(a["users"]-a["served"], a["users"]),
               mean_served=ratio(a["served"], a["steps"]), mean_missed=ratio(a["users"]-a["served"], a["steps"]),
               full_rate=ratio(a["full"], a["steps"]), mean_K=ratio(a["K"], a["users"]),
               multiple_rate=ratio(a["multiple"], a["users"]), mean_neighbors=ratio(a["neighbors"], a["covered"]),
               isolated_rate=ratio(a["isolated"], a["covered"]), mean_direct=ratio(a["direct"], a["covered"]))
    return out


def measure(detail, tasks, r, scope, a):
    """从实际分配和输入第一跳复核入口路径计数，保留资源竞争的原始分母。"""
    pending = {x["dag_id"] for x in detail["dags"] if x["status"] == "pending"}
    assert pending == set(detail["active_ids"]) and len(pending) == r["pending"]
    assert (a["served"], a["covered"], a["offers"]) == (r["covered_users"], r["covered_offers"], r["offers"])
    assert not r["early_pending"] and not r["deployed"]["pending"] and not r["invalid_placements"]
    q = Counter(U=0, N=0, forced=0)
    for d in detail["dags"]:
        user, m, mask, cycles, children = tasks[d["dag_id"]]
        assert (user, m, bool(mask.any())) == (d["ue"], d["manager"], d["covered"])
        chosen = set(d["assigned"]) - {None}
        assert set(d["started_uavs"]) <= chosen <= set(d["candidates"])
        if scope == "A":
            assert chosen <= {m}
        if scope != "C":
            assert len(chosen) <= 1
        for j, dest in enumerate(d["assigned"]):
            if dest is None:
                continue
            q["planned"] += cycles[j]
            if j not in children:
                q["U"] += 1
                if dest != m:
                    q["N"] += 1
                    q["forced"] += int(not mask[dest])
    traffic = r["traffic"]
    assert q["U"] == traffic.get("ground_to_air/input", {}).get("jobs", 0)
    q["R"] = traffic.get("ground_to_air/input/relayed", {}).get("jobs", 0)
    assert 0 <= q["forced"] <= q["R"] <= q["N"] <= q["U"]
    q["optional"] = q["R"] - q["forced"]
    q["cross_bits"] = traffic["cross_uav"]["sent_bits"]
    for key in ("offers", "covered", "demand", "covered_demand", "steps"):
        q[key] = a[key]
    for prefix in ("", "covered_", "uncovered_", "early_"):
        for key in ("offers", "completed", "timed_out", "pending", "total_delay_s"):
            q[prefix+key] = r[prefix+key]
    for key in ("offers", "completed", "timed_out", "pending", "total_delay_s"):
        q["deployed_"+key] = r["deployed"][key]
    for k in ("eligible", "assigned_neighbor", "started_neighbor", "multi", "edges", "cross_edges"):
        q[k] = r["cooperation"][k]
    for k in ("busiest", "others", "outside"):
        for field in ("offers", "completed"):
            q[k+"_"+field] = r["hotspots"][k][field]
    for i in range(5):
        cpu = r["cpu"][f"uav{i}"]
        q[f"busy{i}"] = cpu["busy_s"]
        q["busy"] += cpu["busy_s"]
        q["backlog"] += cpu["mean_backlog_s"] * a["steps"]
        q["queue"] += cpu["queue_s"]
        q["ready"] += cpu["ready"]
    q["actual"] = r["uav_cycles"]["total"]
    assert math.isclose(q["actual"], q["busy"] * 5e9, rel_tol=1e-9)
    q["timeout_cycles"] = r["uav_cycles"]["timed_out"]
    q["gap"] = r["mean_gap"]
    q["episodes"] = 1
    q["hops"] = r["mean_active_hops"] * a["steps"]
    for key in ("nodes", "ready", "queue_s", "predecessor_s"):
        q["non_entry_"+key] = r["non_entry"][key]
    link = r["links"]["air_to_air"]
    q.update(air_jobs=link["jobs"], air_bits=link["sent_bits"], air_wait=link["queue_s"],
             air_backlog=link["mean_backlog_bits"] * a["steps"])
    for key, val in r.items():
        if key.endswith("_energy_j"):
            q[key] = val
    return q


def task_rates(q):
    """先加总实际周期与各项等待，再按对应计数归一化。"""
    n, seconds = q["covered"], q["steps"]
    out = dict(q)
    for key in ("eligible", "assigned_neighbor", "started_neighbor", "multi"):
        out[key+"_rate"] = ratio(q[key], n)
    for key in ("demand", "covered_demand", "planned", "actual"):
        out[key+"_Gcps"] = q[key] / (seconds*1e9)
    for key in ("", "covered_", "uncovered_", "early_", "deployed_", "busiest_", "others_", "outside_"):
        out[key+"on_time"] = ratio(q[key+"completed"], q[key+"offers"])
        if key+"total_delay_s" in q:
            out[key+"delay_s"] = ratio(q[key+"total_delay_s"], q[key+"offers"])
    for i in range(5):
        out[f"cpu{i}"] = q[f"busy{i}"] / seconds
    for key in q:
        if key.endswith("_energy_j"):
            out["mean_"+key] = q[key] / q["episodes"]
    out.update(N_U=ratio(q["N"], q["U"]), R_N=ratio(q["R"], q["N"]), R_U=ratio(q["R"], q["U"]),
               cross_rate=ratio(q["cross_edges"], q["edges"]), demand_ratio=q["covered_demand"] / (seconds*25e9),
               utilization=q["busy"]/(5*seconds), mean_gap=q["gap"]/q["episodes"],
               mean_backlog_s=q["backlog"]/(5*seconds), ready_wait_s=ratio(q["queue"], q["ready"]),
               timeout_share=ratio(q["timeout_cycles"], q["actual"]), active_hops=q["hops"]/seconds,
               air_queue_s=ratio(q["air_wait"], q["air_jobs"]), air_backlog_bits=q["air_backlog"]/seconds,
               air_bits_per_1000=ratio(q["air_bits"]*1000, n), cross_bits_per_1000=ratio(q["cross_bits"]*1000, n),
               predecessor_s=ratio(q["non_entry_predecessor_s"], q["non_entry_nodes"]),
               non_entry_wait_s=ratio(q["non_entry_queue_s"], q["non_entry_ready"]))
    return out


def read_map(folder, source, side, rows, pairs=run.PAIRS):
    """按本套实际分母核对每局，历史组仅使用已记录的路径计数。"""
    old = side == 0
    dbm = -84 if old else MAPS[side][2]
    users, jobs, layouts = defaultdict(dict), defaultdict(dict), []
    for s, e in pairs:
        frame = load_frame(folder, s, e)
        ref = frame if old else load_frame(source, s, e)
        start, = rows[s, e, "07" if old else "01"]["grid_start_s"]
        layout = {} if old else check_layout(frame, ref, side, dbm)
        layouts.append(dict(seed=s, episode=e, T=start, deployed_steps=200-start, **layout))
        for flight in ("grid", "follow"):
            periods, tasks = geometry(frame, side or 600, dbm, flight, start)
            for k, a in periods.items():
                users[flight, k][s, e] = a
            for g, ref_group in GROUPS.items():
                _, f, scope = scheduling.REFERENCE[ref_group]
                if flight != f:
                    continue
                key = ref_group if old else g
                path = folder / f"seed{s}/details/group{key}-ep{e}.json"
                d = json.loads(path.read_bytes())
                assert d["grid_start_s"] == start and d["group"] == key
                jobs[g][s, e] = measure(d, tasks, rows[s, e, key], scope, periods["all"])
        print("verified", side or "reference", s, e, "T", start, "offers", len(tasks), flush=True)
    return users, jobs, layouts


def sample_sets(pairs):
    """逐局、分种子及全样本分别合并。"""
    yield "pooled", "", pairs
    for s in sorted({s for s, _ in pairs}):
        yield s, "", [p for p in pairs if p[0] == s]
    for s, e in pairs:
        yield s, e, [(s, e)]


def export_map(output, side, data, pairs=run.PAIRS):
    """保留全部分子、分母及可复核的三张简表。"""
    users, jobs, layouts = data
    label = side or "reference"
    run.write_csv(output / "layout.csv", layouts)
    tables = defaultdict(list)
    for seed, ep, keys in sample_sets(pairs):
        h = dict(scene=label, air_loss_db=1.2 if side else 0., seed=seed, episode=ep)
        for (flight, k), values in users.items():
            a = merge(values[p] for p in keys)
            row = dict(**h, flight=flight, period=k, **user_rates(a))
            tables["users"].append(row)
            if seed == "pooled" and k in ("all", "pre", "post"):
                tables["coverage"].append(row)
        for g, values in jobs.items():
            _, flight, scope = scheduling.REFERENCE[GROUPS[g]]
            q = merge(values[p] for p in keys)
            hdr = dict(**h, group=g if side else GROUPS[g], flight=flight, scope=scope)
            row = task_rates(q)
            tables["resources"].append(dict(**hdr, **row))
            if seed == "pooled":
                for name, fields in (
                    ("cooperation", "offers covered on_time covered_on_time delay_s covered_delay_s eligible_rate "
                     "assigned_neighbor_rate started_neighbor_rate multi_rate cross_rate cross_bits U N R N_U R_N R_U forced optional"),
                    ("competition", "demand_Gcps covered_demand_Gcps demand_ratio planned_Gcps actual_Gcps "
                     "utilization mean_gap mean_backlog_s ready_wait_s timeout_share active_hops air_queue_s "
                     "air_backlog_bits predecessor_s non_entry_wait_s air_bits_per_1000 cross_bits_per_1000")):
                    tables[name].append(dict(**hdr, **{k: row[k] for k in fields.split()}))
    for k, rows in tables.items():
        run.write_csv(output / (k+".csv"), rows)
    return tables


def contrasts(data, output, pairs=run.PAIRS):
    """所有差式同步重抽整局，合并各侧独立分母。"""
    indices = np.random.default_rng(1217).integers(len(pairs), size=(10000, len(pairs)))
    scores, details = [], []
    cache = {}

    def rates(side, group, field, den):
        key = side, group, field, den
        if key not in cache:
            users, tasks, _ = data[side]
            x = users[group] if isinstance(group, tuple) else tasks[group]
            a, b = np.array([(x[p][field], x[p][den]) for p in pairs], dtype=float).T
            assert np.all(b > 0), key
            pooled = [a.sum()/b.sum()]
            for seed in run.SEEDS:
                sub = [i for i, p in enumerate(pairs) if p[0] == seed]
                if sub:
                    pooled.append(a[sub].sum()/b[sub].sum())
            cache[key] = (a/b, np.array(pooled), a[indices].sum(1)/b[indices].sum(1))
        return cache[key]

    def compare(label, terms, fields):
        for metric, field, den, scale in fields:
            values = [rates(s, g, field, den) for s, g in terms]
            def delta(xs):
                d = xs[0]
                if len(xs) >= 2:
                    d = d - xs[1]
                if len(xs) == 4:
                    d = d - (xs[2] - xs[3])
                return d * scale
            changes, estimates, boot = map(delta, zip(*values))
            low, high = np.percentile(boot, [2.5, 97.5])
            row = dict(comparison=label, metric=metric, pooled=estimates[0], low=low, high=high,
                       mean=changes.mean(), std=changes.std(), positive=int((changes > 0).sum()),
                       negative=int((changes < 0).sum()), tied=int((changes == 0).sum()))
            for s, v in zip(sorted({p[0] for p in pairs}), estimates[1:]):
                row[f"seed{s}"] = v
            scores.append(row)
            for (s, e), v in zip(pairs, changes):
                details.append(dict(comparison=label, metric=metric, seed=s, episode=e, value=v))

    fields = [("on_time_pp", "completed", "offers", 100), ("covered_pp", "covered_completed", "covered_offers", 100),
              ("delay_s", "total_delay_s", "offers", 1), ("covered_delay_s", "covered_total_delay_s", "covered_offers", 1)]
    for prefix in ("early", "deployed"):
        fields.extend([(prefix+"_pp", prefix+"_completed", prefix+"_offers", 100),
                       (prefix+"_delay_s", prefix+"_total_delay_s", prefix+"_offers", 1)])
    coverage = [("user_pp", "served", "users", 100)]
    for side in data:
        name = str(side or "reference")
        for k in ("all", "post", "pre"):
            for f in ("grid", "follow"):
                compare(f"{name}/{f}/{k}", [(side, (f, k))], coverage)
            compare(f"{name}/follow-grid/{k}", [(side, (f, k)) for f in ("follow", "grid")], coverage)
        for test, a, b in TESTS:
            compare(f"{name}/{test}/{a}-{b}", [(side, a), (side, b)], fields)
    for left, right in [(600, 0), (800, 0), (850, 0), (850, 800), (800, 600), (850, 600)]:
        if left not in data or right not in data:
            continue
        label = f"{left}-{right or 'reference'}"
        for f, k in run.product(("grid", "follow"), ("all", "post")):
            compare(f"{label}/{f}/{k}", [(left, (f, k)), (right, (f, k))], coverage)
        for g in GROUPS:
            compare(f"{label}/{g}", [(left, g), (right, g)], fields)
        for test, a, b in TESTS[:6]:
            compare(f"{label}/{test}/{a}-{b}", [(left, a), (left, b), (right, a), (right, b)], fields)
    run.write_csv(output / "intervals.csv", scores)
    run.write_csv(output / "changes.csv", details)


def run_map(source, side, output):
    """一套六组，三种子并发，全部成功后汇总和串行出图。"""
    matrix, configs = load_map(source, side)
    meta = dict(side_m=side, air_loss_db=1.2, reference=str(source), reference_air_loss_db=0.,
                reference_groups=GROUPS)
    items = run.run_batch(configs, output, matrix, partial(Pairing, matrix), **meta)
    rows = run.finish_batch(output, items, matrix, TESTS, **meta)
    assert len(rows) == 180 and sum(x["env_steps"] for x in rows.values()) == 36000
    data = read_map(output, source, side, rows)
    export_map(output, side, data)
    contrasts({side: data}, output)
    from experiments_v2.runs.plot import plot_users
    plot_users(output)


def combine(source, outputs, target):
    """只读四套真实记录，统一导出跨场景表。"""
    data, tables = {}, defaultdict(list)
    reference, _ = scheduling.read_reference(source)
    for side, folder in [(0, source), *zip(MAPS, outputs)]:
        rows = reference
        if side:
            keys = {(s, e, g) for s, e in run.PAIRS for g in GROUPS}
            rows = run.load_rows(folder, keys, GROUPS)
        data[side] = read_map(folder, source, side, rows)
        dest = target / str(side or "reference")
        dest.mkdir()
        summary = export_map(dest, side, data[side])
        for name in ("coverage", "cooperation", "competition", "users", "resources"):
            tables[name].extend(summary[name])
    for name, rows in tables.items():
        run.write_csv(target / (name+".csv"), rows)
    contrasts(data, target)
    deltas = []
    for name in ("coverage", "cooperation", "competition"):
        series = {(r["scene"], r["flight"], r.get("scope", r.get("period"))): r for r in tables[name]}
        for (side, f, key), a in series.items():
            if side == "reference":
                continue
            for base in ["reference"] + [x for x in MAPS if x < side]:
                b = series[base, f, key]
                delta = {k: a[k]-b[k] for k in a if k not in ("scene", "group", "seed", "episode")
                         and isinstance(a[k], (float, int)) and isinstance(b.get(k), (float, int))}
                deltas.append(dict(table=name, scene_left=side, scene_right=base, flight=f, subset=key, **delta))
    run.write_csv(target / "scene_deltas.csv", deltas)
    write_json(target / "summary.json", dict(reference=str(source), reference_groups=GROUPS,
               reference_air_loss_db=0., air_loss_db=1.2, maps=MAPS, runs=list(map(str, outputs)),
               bootstrap=run.BOOTSTRAP, episodes=540, steps=108000,
               note="交互差按新减旧。比较编号统一为01到06。覆盖内需求含UE可分担量，非UAV实际负载。"))
    print("complete: 540 episodes 108000 steps", flush=True)


def main():
    """只接受指定的三套地图或完成后的离线对照。"""
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--side", type=int, choices=MAPS)
    mode.add_argument("--compare", nargs=3, type=Path)
    args = p.parse_args()
    if args.side:
        run_map(args.source, args.side, args.output)
    else:
        combine(args.source, args.compare, args.output)


if __name__ == "__main__":
    main()

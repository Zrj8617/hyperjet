"""跨时隙规则对照的逐任务、热点、覆盖机会和逐跳统计。"""

from collections import Counter, defaultdict
import math

import numpy as np

from experiments_v2.runs.metrics import count_coverage
from experiments_v2.runs.calibration import (
    DIRECTIONS, STEPS, MeteredRuntime, Readings, ratio, report_group,
)


class TrafficRuntime(MeteredRuntime):
    """按真实活动区间累计各速率所占秒数。"""

    def __init__(self, *args):
        super().__init__(*args)
        self.rates = {name: Counter() for name in DIRECTIONS}
        self.sender_energy = defaultdict(Counter)

    def _advance_clock(self, at):
        dt = at - self.now
        if dt:
            for hop, job in self._active_transfers.items():
                self.rates[hop.link_type.value][job.rate_bps] += dt
                kind, sender = hop.sender_key
                purpose = self._bindings[job.transfer_id].record.purpose
                field = "ue_tx" if kind == "ue" else "return" if purpose == "return" else "tx"
                self.sender_energy[int(self.now)][f"{field}/{sender}"] += job.power_w * dt
        super()._advance_clock(at)


def find_opportunity(record, slot):
    """对尚未开工的节点统计可能补传的输入和已完成前驱的去重输出。"""
    tasks = [t for t in record.tasks.values() if t.start_time_s is None]
    sources = {p[1] for t in tasks for p in t.predecessors
               if record.tasks[p[1]].finish_time_s is not None}
    dag = record.dag
    return dict(slot=slot, remaining_s=dag.deadline_time_s - slot,
                nodes=len(tasks), cycles=sum(t.cpu_cycles for t in tasks),
                input_bits=sum(t.input_bits for t in tasks if not t.predecessors),
                predecessor_bits=sum(dag.output_bits[i] for i in sources))


def add_outcome(counts, row):
    """按到达归组，截断只计条数。"""
    counts["offers"] += 1
    counts[row["status"]] += 1
    if row["settled_s"] is not None:
        counts["total_delay_s"] += row["settled_s"] - row["arrival_s"]


def report_outcome(counts):
    """保留计数和已结算时延和。"""
    n = counts["offers"]
    assert n == counts["completed"] + counts["timed_out"] + counts["pending"]
    return dict(offers=n, completed=counts["completed"], timed_out=counts["timed_out"],
                pending=counts["pending"], total_delay_s=counts["total_delay_s"],
                on_time_rate=ratio(counts["completed"], n),
                average_delay_s=ratio(counts["total_delay_s"], n))


def merge(rows):
    """合并同口径累积量。"""
    total = Counter()
    for row in rows:
        total.update(row)
    return total


def split_coverage(grid, follow):
    """按同一 DAG 的两侧到达覆盖分组。"""
    assert grid.keys() == follow.keys()
    parts = {name: {"grid": Counter(), "follow": Counter()}
             for name in ("neither", "grid_only", "follow_only", "both")}
    for key, left in grid.items():
        right = follow[key]
        name = ("neither", "grid_only", "follow_only", "both")[left["covered"] + 2 * right["covered"]]
        add_outcome(parts[name]["grid"], left)
        add_outcome(parts[name]["follow"], right)
    for side, source in (("grid", grid), ("follow", follow)):
        merged = merge(p[side] for p in parts.values())
        assert merged["offers"] == len(source)
        for status in ("completed", "timed_out", "pending"):
            assert merged[status] == sum(row["status"] == status for row in source.values())
        assert parts["both"][side]["offers"] + parts[side + "_only"][side]["offers"] == sum(
            row["covered"] for row in source.values())
    return parts


def pair_outcomes(before, after, users, *, same_flight=True):
    """在同一回合按 DAG 结算配对，用户变化按到达总数计算。"""
    assert before.keys() == after.keys()
    transitions = Counter()
    groups = {name: [Counter() for _ in range(users)] for name in ("all", "inside", "outside")}
    for key, a in before.items():
        b = after[key]
        assert (a["ue"], a["hotspot"]) == (b["ue"], b["hotspot"])
        if same_flight:
            assert a["covered"] == b["covered"]
        pair = a["status"], b["status"]
        transitions["pending" if "pending" in pair else "_to_".join(pair)] += 1
        for group in ("all", "inside" if a["hotspot"] else "outside"):
            groups[group][a["ue"]].update(offers=1, covered=int(a["covered"]),
                                          before=int(pair[0] == "completed"), after=int(pair[1] == "completed"))
    return dict(dags=dict(transitions), users=groups)


def summarize_pairs(pairs):
    """各局用户独立计数，保留逐用户原覆盖，按到达覆盖率从低到高列出。"""
    transitions = merge(p["dags"] for p in pairs)
    report = {}
    for group in ("all", "inside", "outside"):
        users = [u for p in pairs for u in p["users"][group]]
        values = [(u["covered"] / u["offers"], (u["after"] - u["before"]) / u["offers"])
                  for u in users if u["offers"]]
        delta = [d for _, d in values]
        up, down = sum(d > 0 for d in delta), sum(d < 0 for d in delta)
        n = len(delta)
        report[group] = dict(active=n, empty=len(users) - n, improved=up, tied=n - up - down, declined=down,
                             improved_share=ratio(up, n), tied_share=ratio(n - up - down, n),
                             declined_share=ratio(down, n), mean=ratio(sum(delta), n),
                             median=float(np.median(delta)) if n else None,
                             coverage_delta=sorted(values))
    return dict(dags={k: transitions[k] for k in ("completed_to_completed", "timed_out_to_completed",
                "completed_to_timed_out", "timed_out_to_timed_out", "pending")}, users=report)


class ScenarioReadings(Readings):
    """在标定读数上补充分流、实际开算、覆盖与旧任务计量。"""

    def __init__(self, settings, scope):
        super().__init__(settings)
        self.scope = scope
        self.offers = {}
        self.opportunities = {}
        self.traffic = defaultdict(Counter)
        self.coop = Counter()
        self.zones = {i: Counter() for i in range(4)}
        self.old = {"inside": Counter(), "outside": Counter()}
        self.splits = {}
        self.pairs = {}
        self.transfer_energy = Counter()
        self.by_sender = Counter()
        self.moves = defaultdict(list)
        self.users = 0
        self.trials = 0
        self.scheduler_s = 0.
        self.ue_cycles = Counter()

    def observe(self, snap, runtime, targets, region, scores, elapsed, placements):
        """只读取步首事实，记录首次恢复覆盖和新任务的具体热点。"""
        self.begin(snap, runtime, targets)
        covered = snap.coverage.any(axis=1)
        self.users += int(covered.sum())
        self.scheduler_s += elapsed
        self.trials += sum(map(len, scores.values()))
        self.steps[-1].update(**count_coverage(snap), placements=placements,
                              scheduler_s=elapsed, trials=sum(map(len, scores.values())),
                              remaining_s={d.id: d.deadline_time_s - runtime.now for d in snap.old_dags},
                              uav_positions=snap.uav_positions.tolist())
        plans = defaultdict(set)
        for key, device in placements:
            assert device in snap.choices(key)
            previous = snap.tasks.get(key)
            if previous and previous.device != device:
                self.moves[key[0]].append((snap.slot, key[1], previous.device, device, snap.candidates[key[0]][1]))
            if device is not None:
                plans[key[0]].add(device)
                if self.scope == "A" and device != snap.candidates[key[0]][1]:
                    assert key in snap.tasks and device == snap.tasks[key].device
        for dag_id, nodes in snap.decisions.items():
            if self.scope in ("B", "B0"):
                assert len(plans[dag_id]) <= 1, (dag_id, plans[dag_id])
            if self.scope == "B":
                trials = scores[dag_id]
                assert set(trials) == {u for i in nodes for u in snap.choices((dag_id, i))[1:]}
                assert plans[dag_id] <= {min(trials, key=trials.get)}
        for key, record in runtime.dag_runtimes.items():
            dag = record.dag
            if (key not in self.covered and key not in self.opportunities and covered[dag.ue_id]
                    and dag.arrival_time_s < snap.slot < dag.deadline_time_s):
                self.opportunities[key] = find_opportunity(record, snap.slot)
        distances = np.linalg.norm(snap.ue_positions[:, None, :2] - region.centers, axis=2)
        for dag in snap.new_dags:
            key = dag.id
            ids = np.flatnonzero(distances[dag.ue_id] <= region.radius_m)
            zone = int(ids[0]) + 1 if len(ids) else 0
            candidates = snap.candidates.get(key, ())
            if self.scope == "B" and candidates:
                assert tuple(scores[key]) == candidates[1:], key
            self.offers[key] = dict(ue=dag.ue_id, hotspot=zone, manager=int(snap.manager_uav[dag.ue_id]),
                                    candidates=candidates, demand_cycles=float(dag.cpu_cycles.sum()),
                                    trial_delivery_s={u: t if math.isfinite(t) else None for u, t in scores[key].items()}
                                    if key in scores else None)

    def record_hop(self, paths, job, runtime, end):
        """每跳只入一个方向与用途格，中继路径和跨机前驱为子集。"""
        values = super().record_hop(paths, job, runtime, end)
        direction = job.hop.link_type.value
        purpose = paths[0].purpose
        field = ("ue_tx_energy_j" if job.hop.sender_key[0] == "ue" else
                 "return_energy_j" if purpose == "return" else "tx_energy_j")
        self.transfer_energy[field] += job.tx_energy_j
        self.by_sender[f"{field.removesuffix('_energy_j')}/{job.hop.sender}"] += job.tx_energy_j
        self.traffic[f"{direction}/{purpose}"].update(values)
        if any(len(path.jobs) > 1 for path in paths):
            self.traffic[f"{direction}/{purpose}/relayed"].update(values)
        if any(job is not path.jobs[0] for path in paths):
            self.traffic[f"{direction}/{purpose}/forwarded"].update(values)
        if purpose == "predecessor" and any(p.source is not None and p.target is not None for p in paths):
            self.traffic["cross_uav"].update(values)
        return values

    def record(self, record, runtime):
        """从唯一传输记录和真实任务开始时刻区分分配、执行和转发。"""
        super().record(record, runtime)
        dag = record.dag
        row = self.records[dag.id]
        row.update(self.offers.pop(dag.id))
        status = row["status"]
        end = row["settled_s"] if status != "pending" else STEPS
        nodes = [record.tasks[i].execution_node for i in range(dag.num_tasks)]
        assigned = set(nodes) - {None}
        row["moves"] = self.moves.pop(dag.id, [])
        managers = [row["manager"]] * dag.num_tasks
        for _, node, _, _, owner in row["moves"]:
            managers[node] = owner
        row["placement_managers"] = managers
        neighbor = {i for i, device in enumerate(nodes) if device is not None and device != managers[i]}
        started, running = set(), set()
        ue_s = neighbor_s = 0.
        for task in record.tasks.values():
            if task.start_time_s is None:
                continue
            dt = (task.finish_time_s if task.finish_time_s is not None else end) - task.start_time_s
            if task.execution_node is None:
                ue_s += dt
            else:
                started.add(task.execution_node)
                if task.key[1] in neighbor:
                    running.add(task.key[1])
                    neighbor_s += dt
        cross = sum(nodes[i] is not None and nodes[j] is not None and nodes[i] != nodes[j]
                    for i, j in dag.edges)
        ue = ue_s * self.settings.user.cpu_frequency_hz
        self.ue_cycles[status] += ue
        row.update(assigned=nodes, started_uavs=sorted(started), ue_cycles=ue,
                   neighbor_cycles=neighbor_s * self.settings.uav.cpu_frequency_hz,
                   edges=len(dag.edges), cross_edges=cross)
        row["starts"] = [(i, t.execution_node, t.start_time_s) for i, t in record.tasks.items()
                         if t.start_time_s is not None]
        row["withdrawn_queues"] = [(i, *q) for i, t in record.tasks.items() for q in t.past_queues]
        row["hops"] = [dict(id=j.transfer_id, data=paths[0].data, sender=j.hop.sender_key,
                            target=runtime.router.receiver(j.hop), sent_bits=j.payload_bits - j.remaining_bits,
                            sending_s=j.sending_s, energy_j=j.tx_energy_j, cancelled_s=j.cancelled_s,
                            start_s=j.start_time_s, finish_s=j.finish_time_s)
                       for paths, j in record.iter_hops() if j.source_ready_s is not None]
        involved = {h["target"] for h in row["hops"] if h["sent_bits"] > 0}
        involved.update(h["sender"][1] for h in row["hops"]
                        if h["sent_bits"] > 0 and h["sender"][0] == "uav")
        row["transfer_only_uavs"] = sorted(involved - started - {None})
        row["queues"] = [(i, t.execution_node, t.ready_time_s, t.start_time_s if t.start_time_s is not None else end)
                         for i, t in record.tasks.items() if t.ready_time_s is not None]
        assert started <= assigned and running <= neighbor
        if row["covered"]:
            self.coop.update(covered=1, eligible=int(len(row["candidates"]) > 2),
                             assigned_neighbor=int(bool(neighbor)), started_neighbor=int(bool(running)),
                             multi=int(len(started) >= 2), edges=len(dag.edges), cross_edges=cross)
            self.coop[f"uav{len(started)}"] += 1
        else:
            if dag.id not in self.opportunities:
                assert not assigned and status != "completed", dag.id
            first = self.opportunities.get(dag.id)
            category = ("pending" if status == "pending" else "never" if first is None else
                        "unstarted" if first["nodes"] else "all_started")
            row.update(opportunity=first, category=category)
            old = self.old["inside" if row["hotspot"] else "outside"]
            old[status] += 1
            if status == "timed_out":
                old[category] += 1
            old[status + "_ue_cycles"] += ue
        zone = self.zones[row["hotspot"]]
        add_outcome(zone, row)
        zone.update(covered=int(row["covered"]), demand_cycles=row["demand_cycles"],
                    uav_cycles=row["uav_cycles"], neighbor_cycles=row["neighbor_cycles"],
                    assigned_neighbor=int(bool(neighbor)), started_neighbor=int(bool(running)))

    def finish(self, runtime, metrics, path):
        """对账后保存活动秒加权的原始速率表和期末积压。"""
        self.verify(runtime, metrics)
        assert not self.offers and self.records.keys() == set(range(metrics.offers))
        assert math.isclose(sum(self.ue_cycles.values()), self.cpu["ue"]["busy_s"] *
                            self.settings.user.cpu_frequency_hz, abs_tol=1e-3)
        assert self.coop["covered"] == metrics.covered_offers
        assert sum(len(r["moves"]) for r in self.records.values()) == metrics.changes["changed"]
        if self.scope != "B":
            assert self.trials == 0, self.scope
        for key, entry in metrics.report()["coverage"].items():
            n, d = {"new": ("covered_offers", "offers"), "old": ("covered_old", "old_dags"),
                    "all": ("covered_all", "all_dags"), "ue": ("covered_users", "user_count")}[key]
            assert (entry["covered"], entry["total"]) == tuple(sum(step[f] for step in self.steps) for f in (n, d))
        assert sum(step["covered_offers"] for step in self.steps) == metrics.covered_offers
        assert sum(step["offers"] for step in self.steps) == metrics.offers
        self.order = sorted(range(1, 4), key=lambda i: (-self.zones[i]["demand_cycles"], i))
        self.final_links, self.final_unrouted = self.read_backlog(runtime)
        self.rate_path = path
        for k in ("ue_tx_energy_j", "tx_energy_j", "return_energy_j"):
            assert math.isclose(self.transfer_energy[k], metrics.energy[k], abs_tol=1e-8), k
        for key, energy in merge(runtime.sender_energy.values()).items():
            assert math.isclose(energy, self.by_sender[key], abs_tol=1e-8), (key, energy, self.by_sender[key])
        for step in self.steps:
            step["sender_energy_j"] = dict(runtime.sender_energy[step["slot"]])
        for name, link in self.links.items():
            cells = merge(self.traffic[f"{name}/{purpose}"] for purpose in ("input", "predecessor", "return"))
            for field in ("jobs", "sent_bits", "sending_s", "queue_s", "paused_s"):
                assert math.isclose(cells[field], link[field], abs_tol=1e-7), (name, field)
        np.savez(path, **{k: np.asarray(list(v.items()), dtype=float).reshape(-1, 2)
                          for k, v in runtime.rates.items()})


def report_zone(c):
    """按实际需求汇总热点，恢复覆盖后的分流也计入该区全部到达。"""
    return dict(**report_outcome(c), demand_cycles=c["demand_cycles"], covered=c["covered"],
                coverage=ratio(c["covered"], c["offers"]), uav_cycles=c["uav_cycles"],
                neighbor_cycles=c["neighbor_cycles"], assigned_neighbor=c["assigned_neighbor"],
                started_neighbor=c["started_neighbor"],
                assigned_share=ratio(c["assigned_neighbor"], c["offers"]),
                started_share=ratio(c["started_neighbor"], c["offers"]))


def report_old(c, zone):
    """只用已超时且有未开工节点的恢复覆盖任务估算宽松上界。"""
    timed = c["never"] + c["all_started"] + c["unstarted"]
    assert timed == c["timed_out"]
    uncovered = timed + c["pending"] + c["completed"]
    assert uncovered == zone["offers"] - zone["covered"]
    return dict(offers=zone["offers"], uncovered=uncovered, timed_out=timed, completed=c["completed"],
                never=c["never"], all_started=c["all_started"], unstarted=c["unstarted"],
                pending=c["pending"], timed_out_ue_cycles=c["timed_out_ue_cycles"],
                pending_ue_cycles=c["pending_ue_cycles"], upper_share=ratio(c["unstarted"], timed),
                per_thousand=ratio(1000 * c["unstarted"], zone["offers"]))


def report_rates(samples, link):
    """以活动秒作权重，取累计权重首次达到分位点的实际速率。"""
    rate, seconds = samples.T
    order = rate.argsort()
    mass = seconds[order].cumsum()
    total = float(seconds.sum())
    assert math.isclose(total, link["sending_s"], abs_tol=1e-7)
    assert math.isclose(float(np.dot(rate, seconds)), link["sent_bits"], rel_tol=1e-8, abs_tol=0.1)
    values = [float(rate[order[mass.searchsorted(p * total)]]) if total else None for p in (.1, .5, .9)]
    return dict(mean_bps=ratio(link["sent_bits"], total), p10_bps=values[0], p50_bps=values[1], p90_bps=values[2])


def summarize_scenario(items):
    """单局、分种子和全组统一先累加分子分母。"""
    out = report_group(items)
    readings = [item[2] for item in items]
    c = merge(r.coop for r in readings)
    n = out["covered_offers"]
    dist = {i: c[f"uav{i}"] for i in range(6)}
    assert sum(dist.values()) == n and sum(dist[i] for i in range(2, 6)) == c["multi"]
    coop = dict(covered=n, started_uavs=dist, edges=c["edges"], cross_edges=c["cross_edges"],
                cross_share=ratio(c["cross_edges"], c["edges"]))
    for field in ("eligible", "assigned_neighbor", "started_neighbor", "multi"):
        coop[field] = c[field]
        coop[field + "_share"] = ratio(c[field], n)
    assert c["started_neighbor"] <= c["assigned_neighbor"] <= n
    assert c["eligible"] <= n
    out["paired"] = {name: summarize_pairs([r.pairs[name] for r in readings]) for name in readings[0].pairs}
    zones = {f"hotspot{i}": merge(r.zones[i] for r in readings) for i in range(1, 4)}
    zones["inside"] = merge(zones.values())
    zones["outside"] = merge(r.zones[0] for r in readings)
    zones["busiest"] = merge(r.zones[r.order[0]] for r in readings)
    zones["others"] = merge(r.zones[i] for r in readings for i in r.order[1:])
    zones["all"] = merge((zones["inside"], zones["outside"]))
    assert zones["busiest"]["offers"] + zones["others"]["offers"] == zones["inside"]["offers"]
    for k in ("offers", "completed", "timed_out", "pending", "total_delay_s"):
        assert math.isclose(zones["all"][k], out[k]), k
    assert math.isclose(zones["all"]["uav_cycles"], out["uav_cycles"]["total"])
    old = {k: merge(r.old[k] for r in readings) for k in ("inside", "outside")}
    old["all"] = merge(old.values())
    out["old"] = {k: report_old(v, zones[k]) for k, v in old.items()}
    assert out["old"]["all"]["timed_out"] == out["uncovered_timed_out"]
    assert out["old"]["all"]["pending"] == out["uncovered_pending"]
    assert out["old"]["all"]["completed"] == out["uncovered_completed"]
    users = sum(r.users for r in readings)
    population = readings[0].settings.user.count * out["env_steps"]
    out.update(cooperation=coop, hotspots={k: report_zone(v) for k, v in zones.items()},
               covered_users=users, user_slots=population, user_coverage=ratio(users, population),
               scheduler_s=sum(r.scheduler_s for r in readings), trials=sum(r.trials for r in readings))
    if readings[0].splits:
        out["flight_sets"] = {
            name: {side: report_outcome(merge(r.splits[name][side] for r in readings))
                   for side in ("grid", "follow")} for name in readings[0].splits}
    cycles = merge(r.ue_cycles for r in readings)
    out["ue_cycles"] = dict(total=sum(cycles.values()), timed_out=cycles["timed_out"],
                            completed=cycles["completed"], pending=cycles["pending"],
                            timeout_share=ratio(cycles["timed_out"], sum(cycles.values())))
    for k, cpu in out["cpu"].items():
        cpu["cycles"] = cpu["busy_s"] * (readings[0].settings.user if k == "ue" else readings[0].settings.uav).cpu_frequency_hz
    gaps = []
    for r in readings:
        busy = [v["busy_s"] / STEPS for k, v in r.cpu.items() if k != "ue"]
        gaps.append(max(busy) - min(busy))
    out.update(utilization_gaps=gaps, mean_gap=float(np.mean(gaps)))
    out["sender_energy_j"] = dict(merge(r.by_sender for r in readings))
    out["traffic"] = {}
    keys = sorted({k for r in readings for k in r.traffic} | {"cross_uav"})
    for k in keys:
        cell = merge(r.traffic.get(k, {}) for r in readings)
        out["traffic"][k] = {f: cell[f] for f in ("jobs", "sent_bits", "queue_s", "paused_s", "sending_s", "energy_j")}
        out["traffic"][k]["mean_queue_s"] = ratio(cell["queue_s"], cell["jobs"])
    arrays = defaultdict(list)
    for r in readings:
        with np.load(r.rate_path) as data:
            for k in DIRECTIONS:
                arrays[k].append(data[k])
    for k, link in out["links"].items():
        link.update(mean_queue_s=ratio(link["queue_s"], link["jobs"]),
                    final_bits=sum(r.final_links[k] for r in readings),
                    **report_rates(np.concatenate(arrays[k]), link))
    out["unrouted_final_bits"] = {k: sum(r.final_unrouted[k] for r in readings) for k in ("ue", "uav")}
    return out

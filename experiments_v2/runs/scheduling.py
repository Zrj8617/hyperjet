"""在同一批外生样本上比较首次选机、整条试排及带宽变化。"""

import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.settings import (
    ChannelConfig, DAGConfig, RegionConfig, SchedulingConfig, Settings, UAVConfig, UserConfig,
)
from experiments_v2.runs import scenario


MATRIX = {
    "19": (-84, "grid", "B0"), "20": (-84, "follow", "B0"),
    "21": (-84, "grid", "B"), "22": (-84, "grid", "C"),
    "23": (-84, "follow", "B"), "24": (-84, "follow", "C"),
}
BANDWIDTH = {g: 20e6 if scope == "B0" else 30e6 for g, (_, _, scope) in MATRIX.items()}
REFERENCE = {
    "07": (-84, "grid", "A"), "08": (-84, "grid", "B"), "09": (-84, "grid", "C"),
    "10": (-84, "follow", "A"), "11": (-84, "follow", "B"), "12": (-84, "follow", "C"),
}
GRID = {"20": "19", "23": "21", "24": "22"}
TOTALS = (117311, 114928, 102509)


def comparisons():
    """交互项按四个组号依次作两对差，再用高带宽差减低带宽差。"""
    for a, b, c, first, wide_b, wide_c in (("07", "08", "09", "19", "21", "22"),
                                          ("10", "11", "12", "20", "23", "24")):
        yield "B0-A", first, a
        yield "B-B0", b, first
        yield "C-B0", c, first
        yield "B30-B20", wide_b, b
        yield "C30-C20", wide_c, c
        yield "C30-B30", wide_c, wide_b
        yield "interaction", wide_c, wide_b, c, b
        yield "C20-B20", c, b


def load_configs(source):
    """核对原批配置，仅给指定组覆盖带宽，保留地空双向门限。"""
    expected = json.loads((source / "config/group07.json").read_text())["environment"]
    for g, spec in REFERENCE.items():
        cfg = json.loads((source / "config" / f"group{g}.json").read_text())
        assert (cfg["dbm"], cfg["flight"], cfg["scope"]) == spec and cfg["group"] == g, g
        assert cfg["environment"] == expected, g
    base = Settings(RegionConfig(**expected["region"]), UserConfig(**expected["user"]),
                    UAVConfig(**expected["uav"]), DAGConfig(**expected["dag"]),
                    ChannelConfig(**expected["channel"]), SchedulingConfig(**expected["scheduling"]))
    assert (base.channel.min_received_power_dbm, base.channel.total_bandwidth_hz) == (-84, 20e6)
    return {g: base._replace(channel=replace(base.channel, total_bandwidth_hz=hz))
            for g, hz in BANDWIDTH.items()}


def check_totals(rows, groups):
    """每组逐局核对三个到达窗口的总样本数。"""
    for g in groups:
        data = [rows[s, e, g] for s, e in scenario.PAIRS]
        totals = (sum(r["offers"] for r in data), sum(r["early_offers"] for r in data),
                  sum(r["deployed"]["offers"] for r in data))
        assert totals == TOTALS, (g, totals)


def read_reference(source):
    """只读原批逐局整数、时延和与网格到位时刻。"""
    rows = {}
    for seed in scenario.SEEDS:
        with (source / f"seed{seed}/metrics.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["group"] not in REFERENCE:
                    continue
                key = (seed, row["episode"], row["group"])
                assert row["seed"] == seed and key not in rows and row["env_steps"] == scenario.STEPS, key
                rows[key] = row
    expected = {(s, e, g) for s, e in scenario.PAIRS for g in REFERENCE}
    assert rows.keys() == expected, rows.keys() ^ expected
    check_totals(rows, REFERENCE)
    starts = {}
    for s, e in scenario.PAIRS:
        starts[s, e] = rows[s, e, "07"]["grid_start_s"][0]
        for g in REFERENCE:
            assert rows[s, e, g]["grid_start_s"] == [starts[s, e]], (s, e, g)
    return rows, starts


class Pairing(scenario.Pairing):
    """复用原批外生帧与轨迹，同带宽内核对 ERS。"""

    matrix = MATRIX

    def __init__(self, source, starts, seed, episode):
        super().__init__()
        self.arrived = starts[seed, episode]
        self.path = source / f"seed{seed}/details/paired-ep{episode}.json"
        frames = json.loads(self.path.read_text())
        for t in range(scenario.STEPS):
            frame = frames["common"][str(t)]
            for d in frame["dags"]:
                d[5] = [tuple(edge) for edge in d[5]]
            frame["dags"] = [tuple(d) for d in frame["dags"]]
            self.common[t] = frame
            for flight in ("grid", "follow"):
                state = frames["flights"][f"-84/{flight}/{t}"]
                state["candidates"] = {int(k): tuple(v) for k, v in state["candidates"].items()}
                state["order"] = [tuple(key) for key in state["order"]]
                self.flights[flight, t] = state
        self.orders = {}

    def check_flight(self, group, slot, state):
        """原物理帧跨带宽相同，同带宽从本组或原批取排序参照。"""
        _, flight, scope = MATRIX[group]
        ref = self.flights[flight, slot]
        for k in ("uav", "after", "coverage", "managers", "adjacency", "candidates"):
            assert state[k] == ref[k], (group, slot, k)
        if scope == "B":
            self.orders[flight, slot] = state["order"]
        else:
            order = ref["order"] if scope == "B0" else self.orders[flight, slot]
            assert state["order"] == order, (group, slot, "ERS")

    def save(self, path):
        """原批共同字段只记来源，另存两种飞行的 30 MHz 顺序。"""
        assert len(self.orders) == 2 * scenario.STEPS, path
        scenario.save_detail(path, dict(reference=str(self.path), groups=list(MATRIX), grid_start_s=self.arrived,
                                        order_30mhz={f"{f}/{t}": v for (f, t), v in self.orders.items()}))


def finish_batch(output, items, reference, metadata):
    """只统计六组新增预算，原六组仅参与跨批配对。"""
    rows = scenario.load_rows(output, items, MATRIX)
    assert len(rows) == 180 and sum(r["env_steps"] for r in rows.values()) == 36000
    check_totals(rows, MATRIX)
    for (s, e, g), row in rows.items():
        _, flight, scope = MATRIX[g]
        ref = reference[s, e, "07" if flight == "grid" else "10"]
        for field in ("offers", "early_offers", "grid_start_s", "covered_offers", "covered_users",
                      "flight_segments", "flight_energy_j"):
            assert row[field] == ref[field], (s, e, g, field)
        assert row["deployed"]["offers"] == ref["deployed"]["offers"], (s, e, g)
        if scope != "C":
            assert row["cooperation"]["multi"] == 0, (s, e, g)
        if scope != "B":
            assert row["trials"] == 0, (s, e, g)
        if g in GRID:
            scenario.check_split(rows, s, e, g, GRID[g])
    comparison = scenario.differences(reference | rows, list(comparisons()))
    scenario.export_results(output, items, rows, MATRIX, comparison, **metadata)


def main():
    """只启动编号 19 至 24 的配对规则实验。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.reference.resolve(), args.output.resolve()
    configs = load_configs(source)
    reference, starts = read_reference(source)
    metadata = dict(reference=str(source), reference_groups=REFERENCE, bandwidth_hz=BANDWIDTH,
                    grid_pairs=GRID, comparisons=list(comparisons()))
    print("reference", source, "rows", len(reference), "pairs", len(starts), flush=True)
    items = scenario.run_batch(configs, output, MATRIX, partial(Pairing, source, starts), **metadata)
    finish_batch(output, items, reference, metadata)


if __name__ == "__main__":
    main()

"""离线核对一个真实回合的超图边界、特征和 KaHyPar 划分。"""

import argparse
from collections import Counter
from dataclasses import replace
import importlib.metadata
import json
from pathlib import Path
import sys
from time import perf_counter
import tomllib
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.settings import load_settings
from environment_v2.simulator import Simulator
from methods_v2.baselines.policies import choose_local, follow_users
from methods_v2.ers import ERS
from methods_v2.hypergraph.graph import GraphBuilder
from methods_v2.hypergraph import partition
from methods_v2.hypergraph.types import NodeType, HyperedgeType as Edge, MemberRole as Role


def read_edges(graph):
    """将稀疏关联还原成带成员角色的超边，供独立核对。"""
    result = []
    for e, kind in enumerate(graph.edge_types):
        mask = graph.incidence_edges == e
        members = list(zip(graph.incidence_nodes[mask].tolist(),
                           graph.incidence_roles[mask].tolist()))
        assert len({node for node, _ in members}) == len(members)
        result.append((int(kind), tuple(sorted(members))))
    return Counter(result)


def expect_edges(snapshot, graph, owner, switches):
    """按快照独立枚举期望成员集合和角色。"""
    expected = []
    dags = [d for d in snapshot.new_dags if d.ue_id in graph.ue_indices]

    def add(kind, members):
        expected.append((int(kind), tuple(sorted(members))))

    for dag in dags:
        if switches["dag_dependency"]:
            for p, c in dag.edges:
                add(Edge.DAG_DEPENDENCY, [(graph.task_indices[dag.id, p], Role.PARENT_TASK),
                                          (graph.task_indices[dag.id, c], Role.CHILD_TASK)])
        if switches["k_neighborhood"]:
            for t in range(dag.num_tasks):
                parents = {p for p, c in dag.edges if c == t}
                grandparents = {p for p, c in dag.edges if c in parents} - parents
                if len(parents | grandparents | {t}) >= 3:
                    add(Edge.K_NEIGHBORHOOD,
                        [(graph.task_indices[dag.id, t], Role.CENTER_TASK)]
                        + [(graph.task_indices[dag.id, p], Role.PARENT_ANCESTOR) for p in parents]
                        + [(graph.task_indices[dag.id, p], Role.GRANDPARENT_ANCESTOR)
                           for p in grandparents])
    for u in graph.ue_ids:
        tasks = [graph.task_indices[d.id, t] for d in dags if d.ue_id == u
                 for t in range(d.num_tasks)]
        if tasks and switches["ownership"]:
            add(Edge.OWNERSHIP, [(graph.ue_indices[u], Role.OWNER_UE)]
                + [(t, Role.OWNED_TASK) for t in tasks])
        covering = set(np.flatnonzero(snapshot.coverage[u])) & set(graph.uav_ids)
        if covering and switches["coverage"]:
            add(Edge.COVERAGE, [(graph.ue_indices[u], Role.COVERED_UE)]
                + [(graph.uav_indices[j], Role.COVERING_UAV) for j in covering])
    if switches["service"]:
        for i in graph.uav_ids if owner is None else [owner]:
            users = {u for u in graph.ue_ids if snapshot.manager_uav[u] == i
                     and snapshot.coverage[u, i]}
            neighbors = (set(np.flatnonzero(snapshot.uav_adjacency[i])) & set(graph.uav_ids)) - {i}
            add(Edge.SERVICE, [(graph.uav_indices[i], Role.MAIN_UAV)]
                + [(graph.uav_indices[j], Role.NEIGHBOR_UAV) for j in neighbors]
                + [(graph.ue_indices[u], Role.SERVED_UE) for u in users]
                + [(graph.task_indices[d.id, t], Role.SERVED_TASK)
                   for d in dags if d.ue_id in users for t in range(d.num_tasks)])
    return Counter(expected)


def check_graph(snapshot, graph, owner, features, builder):
    """核对完整节点集合、候选映射、八维特征及五类基础超边。"""
    if owner is None:
        uavs = set(range(len(snapshot.uav_positions)))
        users = set(range(len(snapshot.ue_positions)))
    else:
        uavs = {owner} | set(np.flatnonzero(snapshot.uav_adjacency[owner]))
        users = set(np.flatnonzero((snapshot.manager_uav == owner) & snapshot.coverage[:, owner]))
    assert set(graph.uav_ids) == uavs
    assert set(graph.ue_ids) == users
    keys = {(d.id, t) for d in snapshot.new_dags if d.ue_id in users for t in range(d.num_tasks)}
    assert set(graph.task_keys) == keys
    assert graph.num_nodes == len(uavs) + len(users) + len(keys)
    for values, columns in ((graph.uav_features, 5), (graph.ue_features, 3),
                            (graph.task_features, 8)):
        assert values.dtype == np.float32 and values.ndim == 2 and values.shape[1] == columns
        assert np.isfinite(values).all()
        assert not np.shares_memory(values, snapshot.uav_positions)
        assert not np.shares_memory(values, snapshot.ue_positions)
        assert not np.shares_memory(values, features.task_features)
    for values in (graph.incidence_nodes, graph.incidence_edges, graph.incidence_roles, graph.edge_types):
        assert values.dtype == np.int32 and values.ndim == 1
    assert len(graph.incidence_nodes) == len(graph.incidence_edges) == len(graph.incidence_roles)
    assert np.all((graph.incidence_nodes >= 0) & (graph.incidence_nodes < graph.num_nodes))
    assert np.all((graph.incidence_edges >= 0) & (graph.incidence_edges < len(graph.edge_types)))
    assert list(graph.uav_indices.values()) == list(range(len(uavs)))
    assert list(graph.ue_indices.values()) == list(range(len(uavs), len(uavs) + len(users)))
    assert list(graph.task_indices.values()) == list(range(len(uavs) + len(users), graph.num_nodes))
    assert graph.task_features.shape == (len(keys), 8)
    scales = builder.scales
    np.testing.assert_array_equal(graph.uav_features[:, :2],
                                  (snapshot.uav_positions[graph.uav_ids, :2] / scales.position).astype(np.float32))
    np.testing.assert_array_equal(graph.ue_features[:, :2],
                                  (snapshot.ue_positions[graph.ue_ids, :2] / scales.position).astype(np.float32))
    counts = snapshot.coverage[np.ix_(graph.ue_ids, graph.uav_ids)].sum(axis=1)
    np.testing.assert_array_equal(graph.ue_features[:, 2], (counts / builder.settings.uav.count).astype(np.float32))
    common = {key: features.task_features[t, 0, :8] for t, key in enumerate(features.keys)}
    for row, key in enumerate(graph.task_keys):
        if key in common:
            np.testing.assert_array_equal(graph.task_features[row], common[key])
        else:
            dag = next(d for d in snapshot.new_dags if d.id == key[0])
            t = key[1]
            entry = all(c != t for _, c in dag.edges)
            expected = np.array([
                dag.cpu_cycles[t] / scales.task_cycles, dag.output_bits[t] / scales.bits,
                entry, all(p != t for p, _ in dag.edges), 0.0,
                dag.input_bits[t] / scales.bits if entry else 0.0,
                dag.cpu_cycles.sum() / scales.dag_cycles, dag.num_tasks / scales.dag_tasks,
            ], dtype=np.float32)
            np.testing.assert_array_equal(graph.task_features[row], expected)
    for dag in snapshot.new_dags:
        if dag.ue_id in users and dag.id in snapshot.candidates:
            assert all(j is None or j in graph.uav_indices for j in snapshot.candidates[dag.id])
    assert read_edges(graph) == expect_edges(snapshot, graph, owner, builder.edges)


def check_partition(graph, result, labels):
    """核对基础图保持完整、全部节点各进入一条划分超边。"""
    base = len(graph.edge_types)
    assert np.array_equal(result.edge_types[:base], graph.edge_types)
    assert np.array_equal(result.incidence_nodes[:len(graph.incidence_nodes)], graph.incidence_nodes)
    assert np.array_equal(result.incidence_roles[:len(graph.incidence_roles)], graph.incidence_roles)
    if labels is None:
        assert result is graph
        return
    assert labels.dtype == np.int32 and labels.shape == (graph.num_nodes,)
    assert np.all((labels >= 0) & (labels < len(graph.uav_ids)))
    added = result.incidence_edges >= base
    assert sorted(result.incidence_nodes[added].tolist()) == list(range(graph.num_nodes))
    assert np.all(result.incidence_roles[added] == Role.PARTITION_MEMBER)
    for e in range(base, len(result.edge_types)):
        assert result.edge_types[e] == Edge.PARTITION
        members = result.incidence_nodes[result.incidence_edges == e]
        assert len(set(labels[members])) == 1


def check_options(snapshot, builder, features):
    """补测开关、空任务、单 UAV、空基础边及祖先角色冲突。"""
    original = builder.edges
    for name in original:
        builder.edges = dict(original, **{name: False})
        graphs = [builder.build_local(snapshot, i, features) for i in range(builder.settings.uav.count)]
        graphs.append(builder.build_global(snapshot, features))
        for graph in graphs:
            assert read_edges(graph) == expect_edges(snapshot, graph,
                None if graph is graphs[-1] else int(graph.uav_ids[0]), builder.edges)
            result, labels = partition.partition_graph(graph, builder.edges["partition"])
            check_partition(graph, result, labels)
            if name == "partition":
                assert labels is None
    builder.edges = {key: False for key in original}
    for graph in (builder.build_local(snapshot, 0, features), builder.build_global(snapshot, features)):
        assert len(graph.edge_types) == 0
        assert partition.partition_graph(graph, True) == (graph, None)
    builder.edges = original
    adjacency = np.eye(builder.settings.uav.count, dtype=bool)
    isolated = replace(snapshot, uav_adjacency=adjacency)
    graph = builder.build_local(isolated, 0, features)
    assert len(graph.uav_ids) == 1
    assert partition.partition_graph(graph, True) == (graph, None)
    empty = replace(snapshot, new_dags=[], candidates={})
    empty_features = builder.features.build(empty)
    for owner in [*range(builder.settings.uav.count), None]:
        graph = (builder.build_global(empty, empty_features) if owner is None
                 else builder.build_local(empty, owner, empty_features))
        check_graph(empty, graph, owner, empty_features, builder)
        assert graph.task_features.shape == (0, 8)
    # 强制出现可见性裁剪和父/祖父重叠，补足真实轨迹未必遇到的边界。
    dag = snapshot.new_dags[0]
    dag = replace(dag, edges=[(0, 1), (1, 2), (0, 2)])
    adjacency[0, 1] = adjacency[1, 0] = True
    adjacency[1, 2] = adjacency[2, 1] = True
    coverage, managers = snapshot.coverage.copy(), snapshot.manager_uav.copy()
    coverage[dag.ue_id] = True
    managers[dag.ue_id] = 0
    probe = replace(snapshot, new_dags=[dag], uav_adjacency=adjacency,
                    coverage=coverage, manager_uav=managers)
    graph = builder.build_local(probe, 0, features)
    assert set(graph.uav_ids) == {0, 1}
    assert read_edges(graph) == expect_edges(probe, graph, 0, original)
    task = graph.task_indices[dag.id, 0]
    center = graph.task_indices[dag.id, 2]
    for e, kind in enumerate(graph.edge_types):
        members = graph.incidence_nodes[graph.incidence_edges == e]
        if kind == Edge.K_NEIGHBORHOOD and center in members:
            mask = (graph.incidence_edges == e) & (graph.incidence_nodes == task)
            assert graph.incidence_roles[mask].tolist() == [Role.PARENT_ANCESTOR]


def check_backend(graph):
    """用真实图检查无权输入、固定种子复现，并输出原生目标配置。"""
    import kahypar

    create_context = partition.create_context

    def show_context(k):
        context = create_context(k)
        context.suppressOutput(False)
        return context

    with patch.object(partition, "create_context", side_effect=show_context), \
            patch.object(kahypar, "Hypergraph", wraps=kahypar.Hypergraph) as constructor:
        result, labels = partition.partition_graph(graph)
    assert len(constructor.call_args.args) == 5
    native = kahypar.Hypergraph(*constructor.call_args.args)
    assert native.numNodes() == graph.num_nodes
    assert all(native.nodeWeight(v) == 1 for v in native.nodes())
    assert all(native.edgeWeight(e) == 1 for e in native.edges())
    _, repeated = partition.partition_graph(graph)
    np.testing.assert_array_equal(labels, repeated)
    check_partition(graph, result, labels)
    with patch.object(kahypar, "partition") as call:
        assert partition.partition_graph(graph, False) == (graph, None)
    call.assert_not_called()


def describe(values):
    """返回一组数的基本分布摘要。"""
    values = np.asarray(values)
    return dict(min=float(values.min()), mean=float(values.mean()),
                p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)),
                max=float(values.max()))


def add_stats(stats, graph, labels, snapshot):
    """累计非空分区单点比例、DAG 跨区比例及任务负载。"""
    if labels is None:
        stats["skipped"] += 1
        return
    stats["calls"] += 1
    sizes = np.bincount(labels, minlength=len(graph.uav_ids))
    stats["single"] += int(np.sum(sizes == 1))
    stats["nonempty"] += int(np.sum(sizes > 0))
    dags = {d.id: d for d in snapshot.new_dags}
    tasks = np.array(list(graph.task_indices.values()), dtype=int)
    cycles = np.array([dags[d].cpu_cycles[t] for d, t in graph.task_keys])
    for b in range(len(graph.uav_ids)):
        mask = labels[tasks] == b
        stats["task_counts"].append(int(mask.sum()))
        stats["task_cycles"].append(float(cycles[mask].sum()))
    for dag_id in {d for d, _ in graph.task_keys}:
        nodes = [index for (d, _), index in graph.task_indices.items() if d == dag_id]
        if len(nodes) >= 2:
            stats["dags"] += 1
            stats["cut"] += int(len(set(labels[nodes])) >= 2)


def main():
    """运行真实回合，保存简要统计与本次启动版本。"""
    import kahypar

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--episode", type=int, default=0)
    options = parser.parse_args()
    assert [int(v) for v in NodeType] == list(range(3))
    assert [v.name for v in NodeType] == ["UAV", "UE", "TASK"]
    assert [int(v) for v in Edge] == list(range(6))
    assert [v.name for v in Edge] == ["DAG_DEPENDENCY", "K_NEIGHBORHOOD", "OWNERSHIP",
                                    "COVERAGE", "SERVICE", "PARTITION"]
    assert [int(v) for v in Role] == list(range(14))
    assert [v.name for v in Role] == ["PARENT_TASK", "CHILD_TASK", "CENTER_TASK", "PARENT_ANCESTOR",
                                    "GRANDPARENT_ANCESTOR", "OWNER_UE", "OWNED_TASK", "COVERED_UE",
                                    "COVERING_UAV", "MAIN_UAV", "NEIGHBOR_UAV", "SERVED_UE",
                                    "SERVED_TASK", "PARTITION_MEMBER"]
    assert importlib.metadata.version("kahypar") == "1.3.7"
    assert "objective=km1" in partition.PRESET.read_text()
    # 记录真实 Context 调用，验证覆盖 ini 中 seed=-1 的顺序。
    context = Mock(wraps=kahypar.Context())
    with patch.object(kahypar, "Context", return_value=context):
        partition.create_context(5)
    assert [call[0] for call in context.method_calls] == [
        "loadINIconfiguration", "setK", "setEpsilon", "setSeed", "suppressOutput"]
    context.setK.assert_called_once_with(5)
    context.setEpsilon.assert_called_once_with(0.03)
    context.setSeed.assert_called_once_with(42)
    context.loadINIconfiguration.assert_called_once_with(str(partition.PRESET))
    with (ROOT / "config/methods/mappo.toml").open("rb") as file:
        config = tomllib.load(file)["hypergraph"]
    assert len(config["hyperedges"]) == 6 and all(config["hyperedges"].values())
    settings = load_settings(ROOT / "config")
    assert settings.uav.count == 5
    simulator = Simulator(settings)
    snapshot = simulator.reset(options.seed, options.episode)
    ers = ERS(simulator.router, settings)
    builder = GraphBuilder(settings, ers, config)
    check_options(snapshot, builder, builder.features.build(snapshot))
    check_backend(builder.build_global(snapshot))
    rng = np.random.default_rng(np.random.SeedSequence([options.seed, options.episode, 101]))
    stats = {scope: dict(calls=0, skipped=0, single=0, nonempty=0, dags=0, cut=0,
                         task_counts=[], task_cycles=[]) for scope in ("local", "global")}
    timings = []
    slots = 0
    while snapshot is not None:
        features = builder.features.build(snapshot)
        saved, durations = [], []
        for owner in [*range(settings.uav.count), None]:
            graph = (builder.build_global(snapshot, features) if owner is None
                     else builder.build_local(snapshot, owner, features))
            check_graph(snapshot, graph, owner, features, builder)
            before = perf_counter()
            result, labels = partition.partition_graph(graph, config["hyperedges"]["partition"])
            durations.append((perf_counter() - before) * 1000)
            check_partition(graph, result, labels)
            add_stats(stats["global" if owner is None else "local"], graph, labels, snapshot)
            arrays = (result.uav_features, result.ue_features, result.task_features)
            saved.append((arrays, tuple(a.copy() for a in arrays)))
        timings.append([sum(durations[:5]), durations[5], sum(durations)])
        placements = choose_local(snapshot, ers)
        outcome, snapshot = simulator.step(follow_users(snapshot, settings, rng), placements)
        assert outcome.invalid_placements == 0
        for arrays, copies in saved:
            for array, copy in zip(arrays, copies):
                np.testing.assert_array_equal(array, copy)
        slots += 1
        if slots % 25 == 0:
            print(f"checked_slots={slots}", flush=True)
    assert slots == settings.scheduling.arrival_slots
    report = dict(passed=True, seed=options.seed, episode=options.episode, slots=slots,
                  stationary=settings.user.stationary, flight="follow", placement="local",
                  kahypar_version=importlib.metadata.version("kahypar"),
                  objective=partition.OBJECTIVE, epsilon=partition.EPSILON, partition_seed=partition.SEED,
                  config=config, preset=str(partition.PRESET),
                  timing_ms={name: describe(np.asarray(timings)[:, i])
                             for i, name in enumerate(("local_sum", "global", "total"))})
    for scope, row in stats.items():
        report[scope] = dict(calls=row["calls"], skipped=row["skipped"],
                             single_partitions=row["single"], nonempty_partitions=row["nonempty"],
                             r_single=row["single"] / row["nonempty"],
                             cut_dags=row["cut"], eligible_dags=row["dags"],
                             r_dag_cut=row["cut"] / row["dags"],
                             tasks_per_partition=describe(row["task_counts"]),
                             cycles_per_partition=describe(row["task_cycles"]))
    output = ROOT / "output/checks/hypergraph"
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("HYPERGRAPH_PASS", flush=True)


if __name__ == "__main__":
    main()

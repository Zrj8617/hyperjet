"""进程内调用 KaHyPar 并将分区追加为第六类超边。"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from .types import HyperedgeType, MemberRole


PRESET = Path(__file__).resolve().parents[2] / "third_party/kahypar/km1_kKaHyPar_sea20.ini"
OBJECTIVE = "km1"
EPSILON = 0.03
SEED = 42


def create_context(k):
    """读取官方 km1 配置，再固定块数、容差和随机种子。"""
    import kahypar

    context = kahypar.Context()
    context.loadINIconfiguration(str(PRESET))
    context.setK(k)
    context.setEpsilon(EPSILON)
    context.setSeed(SEED)
    context.suppressOutput(True)
    return context


def partition_graph(graph, enabled=True):
    """返回含划分超边的新图及节点分区，跳过时分区为 None。"""
    k = len(graph.uav_ids)
    if not enabled or k <= 1 or len(graph.edge_types) == 0:
        return graph, None
    assert np.all(graph.edge_types < HyperedgeType.PARTITION)
    import kahypar

    # 按边稳定排序，只调整输入关联顺序，不改变节点编号。
    offsets = np.concatenate(([0], np.cumsum(np.bincount(
        graph.incidence_edges, minlength=len(graph.edge_types),
    ))))
    order = np.argsort(graph.incidence_edges, kind="stable")
    hypergraph = kahypar.Hypergraph(graph.num_nodes, len(graph.edge_types),
                                   offsets.tolist(), graph.incidence_nodes[order].tolist(), k)
    kahypar.partition(hypergraph, create_context(k))
    labels = np.array([hypergraph.blockID(v) for v in range(graph.num_nodes)], dtype=np.int32)
    blocks = [np.flatnonzero(labels == b).astype(np.int32) for b in range(k)]
    blocks = [block for block in blocks if len(block)]
    return replace(
        graph,
        incidence_nodes=np.concatenate((graph.incidence_nodes, *blocks)),
        incidence_edges=np.concatenate((graph.incidence_edges, *[
            np.full(len(block), len(graph.edge_types) + b, dtype=np.int32)
            for b, block in enumerate(blocks)
        ])),
        incidence_roles=np.concatenate((graph.incidence_roles,
                                        np.full(graph.num_nodes, MemberRole.PARTITION_MEMBER,
                                                dtype=np.int32))),
        edge_types=np.concatenate((graph.edge_types,
                                   np.full(len(blocks), HyperedgeType.PARTITION, dtype=np.int32))),
    ), labels

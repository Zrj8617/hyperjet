"""从动作前快照独立构造局部与全局稀疏超图。"""

import numpy as np

from methods_v2.mappo.features import FeatureBuilder, TASK_COMMON_DIM
from .types import HyperedgeType as Edge, Hypergraph, MemberRole as Role


class GraphBuilder:
    """复用现有任务特征与尺度，构造前五类基础超边。"""

    def __init__(self, settings, ers, config):
        """接收环境配置、ERS 和 hypergraph 配置段。"""
        self.settings = settings
        self.features = FeatureBuilder(settings, ers, "full")
        self.scales = self.features.scales
        self.edges = config["hyperedges"]

    def build_local(self, snapshot, owner, features=None):
        """只包含主 UAV、一跳 UAV 和主 UAV 关联的被覆盖 UE 及任务。"""
        uavs = [owner] + [int(j) for j in np.flatnonzero(snapshot.uav_adjacency[owner])
                          if j != owner]
        users = np.flatnonzero((snapshot.manager_uav == owner) & snapshot.coverage[:, owner])
        return self._build(snapshot, uavs, users, [owner], features)

    def build_global(self, snapshot, features=None):
        """包含全部 UAV、UE 和本时隙全部新任务。"""
        uavs = list(range(len(snapshot.uav_positions)))
        return self._build(snapshot, uavs, range(len(snapshot.ue_positions)), uavs, features)

    def _build(self, snapshot, uavs, users, services, features):
        scales = self.scales
        if features is None:
            features = self.features.build(snapshot)
        users = [int(u) for u in users]
        user_set = set(users)
        dags = [dag for dag in snapshot.new_dags if dag.ue_id in user_set]
        task_keys = [(dag.id, t) for dag in dags for t in range(dag.num_tasks)]
        uav_indices = {u: i for i, u in enumerate(uavs)}
        ue_indices = {u: len(uavs) + i for i, u in enumerate(users)}
        task_indices = {key: len(uavs) + len(users) + i for i, key in enumerate(task_keys)}

        # 邻居只使用允许交换的任务数和计算量摘要。
        loads = np.zeros((self.settings.uav.count, 2))
        for dag in snapshot.new_dags:
            if dag.id in snapshot.candidates:
                loads[snapshot.manager_uav[dag.ue_id]] += (dag.num_tasks, dag.cpu_cycles.sum())
        uav_features = np.column_stack((
            snapshot.uav_positions[uavs, :2] / scales.position,
            np.full(len(uavs), self.settings.uav.cpu_frequency_hz / scales.frequency),
            loads[uavs] / (scales.tasks, scales.uav_cycles),
        )).astype(np.float32)
        # 覆盖计数也限于当前图的可见 UAV。
        ue_features = np.column_stack((
            snapshot.ue_positions[users, :2] / scales.position,
            snapshot.coverage[np.ix_(users, uavs)].sum(axis=1) / self.settings.uav.count,
        )).astype(np.float32)
        common = {key: features.task_features[i, 0, :TASK_COMMON_DIM] for i, key in enumerate(features.keys)}
        task_features = []
        for dag in dags:
            children = {c for _, c in dag.edges}
            parents = {p for p, _ in dag.edges}
            for t in range(dag.num_tasks):
                key = (dag.id, t)
                if key in common:
                    task_features.append(common[key])
                else:
                    # 覆盖外任务没有候选特征和 ERS rank，沿用公共八维口径。
                    entry = t not in children
                    task_features.append((
                        dag.cpu_cycles[t] / scales.task_cycles, dag.output_bits[t] / scales.bits,
                        float(entry), float(t not in parents), 0.0,
                        dag.input_bits[t] / scales.bits if entry else 0.0,
                        dag.cpu_cycles.sum() / scales.dag_cycles, dag.num_tasks / scales.dag_tasks,
                    ))

        nodes, edges, roles, edge_types = [], [], [], []

        def add_edge(kind, members):
            index = len(edge_types)
            edge_types.append(kind)
            for node, role in members:
                nodes.append(node)
                edges.append(index)
                roles.append(role)

        for dag in dags:
            predecessors = [set() for _ in range(dag.num_tasks)]
            for parent, child in dag.edges:
                predecessors[child].add(parent)
                if self.edges["dag_dependency"]:
                    add_edge(Edge.DAG_DEPENDENCY, [
                        (task_indices[dag.id, parent], Role.PARENT_TASK),
                        (task_indices[dag.id, child], Role.CHILD_TASK),
                    ])
            if self.edges["k_neighborhood"]:
                for t, parents in enumerate(predecessors):
                    grandparents = set().union(*(predecessors[p] for p in parents)) - parents
                    if 1 + len(parents) + len(grandparents) >= 3:
                        add_edge(Edge.K_NEIGHBORHOOD,
                                 [(task_indices[dag.id, t], Role.CENTER_TASK)]
                                 + [(task_indices[dag.id, p], Role.PARENT_ANCESTOR)
                                    for p in sorted(parents)]
                                 + [(task_indices[dag.id, p], Role.GRANDPARENT_ANCESTOR)
                                    for p in sorted(grandparents)])
        for user in users:
            tasks = [task_indices[d.id, t] for d in dags if d.ue_id == user
                     for t in range(d.num_tasks)]
            if self.edges["ownership"] and tasks:
                add_edge(Edge.OWNERSHIP, [(ue_indices[user], Role.OWNER_UE)]
                         + [(t, Role.OWNED_TASK) for t in tasks])
            covering = [j for j in uavs if snapshot.coverage[user, j]]
            if self.edges["coverage"] and covering:
                add_edge(Edge.COVERAGE, [(ue_indices[user], Role.COVERED_UE)]
                         + [(uav_indices[j], Role.COVERING_UAV) for j in covering])
        if self.edges["service"]:
            for owner in services:
                served = {u for u in users if snapshot.manager_uav[u] == owner
                          and snapshot.coverage[u, owner]}
                add_edge(Edge.SERVICE, [(uav_indices[owner], Role.MAIN_UAV)]
                         + [(uav_indices[j], Role.NEIGHBOR_UAV) for j in uavs
                            if j != owner and snapshot.uav_adjacency[owner, j]]
                         + [(ue_indices[u], Role.SERVED_UE) for u in users if u in served]
                         + [(task_indices[d.id, t], Role.SERVED_TASK) for d in dags
                            if d.ue_id in served for t in range(d.num_tasks)])
        return Hypergraph(
            uav_features, ue_features, np.array(task_features, dtype=np.float32).reshape(-1, TASK_COMMON_DIM),
            np.array(uavs, dtype=np.int32), np.array(users, dtype=np.int32), task_keys,
            uav_indices, ue_indices, task_indices,
            np.array(nodes, dtype=np.int32), np.array(edges, dtype=np.int32),
            np.array(roles, dtype=np.int32), np.array(edge_types, dtype=np.int32),
        )

"""稀疏异构超图编码及不相交图拼接。"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .types import HyperedgeType, MemberRole


def batch_graphs(graphs, device=None):
    """拼成节点逐图连续的不相交并集，返回张量与各图节点偏移。"""
    offsets = np.cumsum([0] + [g.num_nodes for g in graphs[:-1]]).tolist()
    edge_offsets = np.cumsum([0] + [len(g.edge_types) for g in graphs[:-1]]).tolist()
    batch = {name: torch.as_tensor(np.concatenate([getattr(g, name) for g in graphs]))
             for name in ("uav_features", "ue_features", "task_features", "edge_types")}
    for name in ("incidence_nodes", "incidence_edges", "incidence_roles"):
        shifts = offsets if name == "incidence_nodes" else edge_offsets
        values = [getattr(g, name) + (shift if name != "incidence_roles" else 0)
                  for g, shift in zip(graphs, shifts)]
        batch[name] = torch.as_tensor(np.concatenate(values), dtype=torch.long)
    for name in ("uav", "ue", "task"):
        values = [list(getattr(g, name + "_indices").values()) for g in graphs]
        batch[name + "_nodes"] = torch.as_tensor(
            np.concatenate([np.asarray(v, dtype=np.int64) + offset
                            for v, offset in zip(values, offsets)]))
    batch["num_nodes"] = sum(g.num_nodes for g in graphs)
    nodes, edges, roles = (batch[name] for name in
                           ("incidence_nodes", "incidence_edges", "incidence_roles"))
    undirected = batch["edge_types"][edges] != HyperedgeType.DAG_DEPENDENCY
    batch["u_nodes"], batch["u_edges"] = nodes[undirected], edges[undirected]
    batch["u_roles"] = roles[undirected]
    parent = (~undirected) & (roles == MemberRole.PARENT_TASK)
    child = (~undirected) & (roles == MemberRole.CHILD_TASK)
    batch["parents"] = nodes[parent][torch.argsort(edges[parent])]
    batch["children"] = nodes[child][torch.argsort(edges[child])]
    batch["degree_e"] = torch.zeros(len(batch["edge_types"])).index_add_(
        0, batch["u_edges"], torch.ones(len(batch["u_edges"])))
    for name, indices in (("in_degree", batch["children"]), ("out_degree", batch["parents"])):
        batch[name] = torch.zeros(batch["num_nodes"]).index_add_(
            0, indices, torch.ones(len(indices)))
    if device is not None:
        batch = {name: value.to(device) if torch.is_tensor(value) else value
                 for name, value in batch.items()}
    return batch, offsets


class HypergraphEncoder(nn.Module):
    """用无向对称聚合和双向 DAG 通道完成门控残差更新。"""

    def __init__(self, uav_dim, ue_dim, task_dim, hidden_size=64, use_role_embedding=True,
                 num_layers=1, relation_split=False, relation_nonlinear=False):
        """创建三类投影和一至两层独立参数的传播结构。"""
        super().__init__()
        if num_layers not in (1, 2):
            raise ValueError("HGNN 传播层数只支持 1 或 2")
        self.uav_projection = nn.Linear(uav_dim, hidden_size)
        self.ue_projection = nn.Linear(ue_dim, hidden_size)
        self.task_projection = nn.Linear(task_dim, hidden_size)
        self.type_embedding = nn.Embedding(3, hidden_size)
        self.role_embedding = nn.Embedding(14, hidden_size)
        self.use_role_embedding = use_role_embedding
        self.relation_split = relation_split
        self.relation_nonlinear = relation_split and relation_nonlinear
        # 正值权重口径沿用 marl_models/hgnn/clean_incidence.py。
        self.raw_type_weights = nn.Parameter(torch.zeros(6))
        if relation_split:
            self.relation_projections = nn.ModuleList([
                nn.Linear(hidden_size, hidden_size) for _ in range(5)
            ])
            self.relation_fusion = (nn.Sequential(
                nn.Linear(hidden_size * 6, hidden_size), nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
            ) if self.relation_nonlinear else nn.Linear(hidden_size * 6, hidden_size))
        else:
            self.message_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.parent_to_child = nn.Linear(hidden_size, hidden_size, bias=False)
        self.child_to_parent = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate = nn.Linear(hidden_size * 2, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.second_layer = (HypergraphEncoder(
            hidden_size, hidden_size, hidden_size, hidden_size, use_role_embedding,
            relation_split=relation_split,
            relation_nonlinear=relation_nonlinear,
        ) if num_layers == 2 else None)

    def get_weights(self):
        """将六类超边的正值权重归一化到均值一。"""
        positive = F.softplus(self.raw_type_weights)
        return positive / positive.mean().clamp_min(1e-12)

    def forward(self, graph):
        """编码单图或不相交并集，输出逐节点表示。"""
        hidden = self._encode(graph)
        if self.second_layer is not None:
            graph = dict(graph)
            for name in ("uav", "ue", "task"):
                graph[name + "_features"] = hidden[graph[name + "_nodes"]]
            hidden = self.second_layer(graph)
        return hidden

    def _encode(self, graph):
        h0 = self.type_embedding.weight.new_zeros((graph["num_nodes"], self.norm.normalized_shape[0]))
        for index, name in enumerate(("uav", "ue", "task")):
            projected = getattr(self, name + "_projection")(graph[name + "_features"])
            if self.relation_nonlinear:
                projected = F.relu(projected)
            h0 = h0.index_copy(0, graph[name + "_nodes"],
                               projected + self.type_embedding.weight[index])
        if len(graph["edge_types"]) == 0 and not self.relation_split:
            return self.norm(h0)
        weights = self.get_weights()
        if self.relation_split:
            channels = self._aggregate_relations(graph, h0)
        else:
            edge_weights = weights[graph["edge_types"].long()]
            u_nodes, u_edges = graph["u_nodes"], graph["u_edges"]
            degree_e = graph["degree_e"]
            degree_v = h0.new_zeros(len(h0)).index_add_(0, u_nodes, edge_weights[u_edges])
            inverse = torch.where(degree_v > 0, degree_v.clamp_min(1e-12).rsqrt(), 0)
            messages = h0[u_nodes]
            if self.use_role_embedding:
                messages = messages + self.role_embedding(graph["u_roles"])
            edge_hidden = h0.new_zeros((len(edge_weights), h0.shape[1])).index_add_(
                0, u_edges, messages * inverse[u_nodes, None])
            edge_hidden = edge_hidden * (edge_weights / degree_e.clamp_min(1))[:, None]
            m_undir = torch.zeros_like(h0).index_add_(0, u_nodes, edge_hidden[u_edges]) * inverse[:, None]

        parents, children = graph["parents"], graph["children"]
        parent_hidden, child_hidden = h0[parents], h0[children]
        if self.use_role_embedding:
            parent_hidden = parent_hidden + self.role_embedding.weight[MemberRole.PARENT_TASK]
            child_hidden = child_hidden + self.role_embedding.weight[MemberRole.CHILD_TASK]
        in_degree, out_degree = graph["in_degree"], graph["out_degree"]
        m_p2c = torch.zeros_like(h0).index_add_(0, children, self.parent_to_child(parent_hidden))
        m_c2p = torch.zeros_like(h0).index_add_(0, parents, self.child_to_parent(child_hidden))
        directed = weights[0] * (
            m_p2c / in_degree.clamp_min(1)[:, None] + m_c2p / out_degree.clamp_min(1)[:, None])
        if self.relation_nonlinear:
            directed = F.relu(directed)
        if self.relation_split:
            m = self.relation_fusion(torch.cat((directed, *channels), dim=-1))
        else:
            m = self.message_projection(m_undir) + directed
        gate = torch.sigmoid(self.gate(torch.cat((h0, m), dim=-1)))
        return self.norm(h0 + gate * m)

    def _aggregate_relations(self, graph, hidden):
        """五类无向关系各自做单位边权的对称归一化聚合。"""
        nodes, edges = graph["u_nodes"], graph["u_edges"]
        messages = hidden[nodes]
        if self.use_role_embedding:
            messages = messages + self.role_embedding(graph["u_roles"])
        channels = []
        for kind, projection in enumerate(self.relation_projections, start=1):
            members = (graph["edge_types"][edges] == kind).to(hidden.dtype)
            degree = hidden.new_zeros(len(hidden)).index_add_(0, nodes, members)
            inverse = torch.where(degree > 0, degree.clamp_min(1).rsqrt(), 0)
            edge_hidden = hidden.new_zeros((len(graph["edge_types"]), hidden.shape[1])).index_add_(
                0, edges, messages * (inverse[nodes] * members)[:, None])
            edge_hidden = edge_hidden / graph["degree_e"].clamp_min(1)[:, None]
            aggregated = torch.zeros_like(hidden).index_add_(0, nodes, edge_hidden[edges])
            channel = projection(aggregated * inverse[:, None])
            channels.append(F.relu(channel) if self.relation_nonlinear else channel)
        return channels

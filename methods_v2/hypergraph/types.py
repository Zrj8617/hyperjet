"""定义固定节点、超边、关联角色编号和紧凑图数据。"""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class NodeType(IntEnum):
    """三类节点的固定编号。"""

    UAV = 0
    UE = 1
    TASK = 2


class HyperedgeType(IntEnum):
    """六类超边的固定编号。"""

    DAG_DEPENDENCY = 0
    K_NEIGHBORHOOD = 1
    OWNERSHIP = 2
    COVERAGE = 3
    SERVICE = 4
    PARTITION = 5


class MemberRole(IntEnum):
    """节点与具体超边关联的固定角色编号。"""

    PARENT_TASK = 0
    CHILD_TASK = 1
    CENTER_TASK = 2
    PARENT_ANCESTOR = 3
    GRANDPARENT_ANCESTOR = 4
    OWNER_UE = 5
    OWNED_TASK = 6
    COVERED_UE = 7
    COVERING_UAV = 8
    MAIN_UAV = 9
    NEIGHBOR_UAV = 10
    SERVED_UE = 11
    SERVED_TASK = 12
    PARTITION_MEMBER = 13


@dataclass
class Hypergraph:
    """按 UAV、UE、TASK 连续编号，映射值均为图内节点编号。"""

    uav_features: np.ndarray
    ue_features: np.ndarray
    task_features: np.ndarray
    uav_ids: np.ndarray
    ue_ids: np.ndarray
    task_keys: list[tuple[int, int]]
    uav_indices: dict[int, int]
    ue_indices: dict[int, int]
    task_indices: dict[tuple[int, int], int]
    incidence_nodes: np.ndarray
    incidence_edges: np.ndarray
    incidence_roles: np.ndarray
    edge_types: np.ndarray

    @property
    def num_nodes(self):
        """返回包括孤立节点在内的节点总数。"""
        return len(self.uav_ids) + len(self.ue_ids) + len(self.task_keys)

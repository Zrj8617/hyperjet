"""组装飞行、放置及联合策略的 rollout minibatch。"""

import numpy as np
import torch

from methods_v2.learning.buffer import RolloutBuffer
from .features import TASK_COMMON_DIM


def pack_graphs(batch, samples, args, joint):
    """将任务字段按局部图对齐，并生成保留整图的任务块。"""
    graphs, candidates, order = [], [], []
    task_offset = 0
    for sample in samples:
        graphs.extend(sample["local_graphs"])
        candidates.extend(sample["candidate_nodes"])
        order.extend(indices + task_offset for indices in sample["slot_task_indices"])
        task_offset += len(sample["owners"])
    batch["local_graphs"] = graphs
    batch["placement_chunks"] = []
    if not getattr(args, "placement_direct_obs", False):
        batch["task_features"] = batch["task_features"][:, :, TASK_COMMON_DIM:]
    if not graphs:
        batch["candidate_nodes"] = torch.empty((0, batch["available_actions"].shape[1]), dtype=torch.long)
        return
    order = torch.from_numpy(np.concatenate(order))
    names = ("task_features", "available_actions", "placements", "owners",
             "placement_log_probs" if joint else "log_probs",
             "placement_advantages" if joint else "advantages")
    for name in names:
        batch[name] = batch[name].index_select(0, order)
    batch["candidate_nodes"] = torch.from_numpy(np.concatenate(candidates))
    limit = getattr(args, "placement_chunk_size", 16384)
    g_start = t_start = tasks = 0
    for g, graph in enumerate(graphs):
        count = len(graph.task_keys)
        if g > g_start and tasks + count - t_start > limit:
            batch["placement_chunks"].append((g_start, g, t_start, tasks))
            g_start, t_start = g, tasks
        tasks += count
    batch["placement_chunks"].append((g_start, len(graphs), t_start, tasks))


def pack_global_graphs(batch, samples):
    """按 minibatch 时隙顺序保存全局图和五项动作前统计。"""
    batch["global_graphs"] = [sample["global_graph"] for sample in samples]
    batch["global_stats"] = torch.from_numpy(np.stack([
        sample["global_stats"] for sample in samples
    ]).astype(np.float32))


def pack_flight_graphs(batch, samples):
    """按时隙及 UAV 顺序保留全部飞行局部图。"""
    batch["flight_graphs"] = [g for sample in samples for g in sample["flight_graphs"]]
    batch["flight_nodes"] = [n for sample in samples for n in sample["flight_nodes"]]


class FlightRolloutBuffer(RolloutBuffer):
    """只组装飞行动作所需字段，不保存放置特征。"""

    def feed_forward_generator(self, advantages, rng):
        """按时隙打乱，保留五架 UAV 的飞行动作和团队价值。"""
        size = len(self.samples) // self.args.num_mini_batch
        order = rng.permutation(len(self.samples))
        for start in range(0, size * self.args.num_mini_batch, size):
            indices = order[start:start + size]
            samples = [self.samples[index] for index in indices]
            agents = samples[0]["observations"].shape[0]
            batch = {name: torch.from_numpy(np.concatenate([
                sample[name] for sample in samples
            ])) for name in ("observations", "flight", "log_probs")}
            batch["states"] = torch.from_numpy(np.stack([
                sample["state"] for sample in samples
            ]))
            batch["value_preds"] = torch.from_numpy(self.value_preds[indices])
            batch["returns"] = torch.from_numpy(self.returns[indices])
            batch["advantages"] = torch.from_numpy(np.repeat(
                advantages[indices], agents, axis=0,
            ))
            if getattr(self.args, "flight_encoder", "mlp") == "hgnn":
                pack_flight_graphs(batch, samples)
            if getattr(self.args, "critic", "mlp") == "hgnn":
                pack_global_graphs(batch, samples)
            yield batch


class PlacementRolloutBuffer(RolloutBuffer):
    """放置按真实任务数拼接；空任务时隙仍保留 critic 样本。"""

    def feed_forward_generator(self, advantages, rng):
        """先由训练器按时隙归一化优势，再展开给各时隙的子任务。"""
        size = len(self.samples) // self.args.num_mini_batch
        order = rng.permutation(len(self.samples))
        for start in range(0, size * self.args.num_mini_batch, size):
            indices = order[start:start + size]
            samples = [self.samples[index] for index in indices]
            agents = samples[0]["observations"].shape[0]
            task_counts = [len(sample["owners"]) for sample in samples]
            batch = {name: torch.from_numpy(np.concatenate([
                sample[name] for sample in samples
            ])) for name in ("observations", "task_features", "available_actions",
                             "placements", "log_probs")}
            batch["owners"] = torch.from_numpy(np.concatenate([
                sample["owners"] + index * agents for index, sample in enumerate(samples)
            ]))
            batch["states"] = torch.from_numpy(np.stack([sample["state"] for sample in samples]))
            batch["value_preds"] = torch.from_numpy(self.value_preds[indices])
            batch["returns"] = torch.from_numpy(self.returns[indices])
            batch["advantages"] = torch.from_numpy(np.repeat(advantages[indices], task_counts, axis=0))
            if getattr(self.args, "placement_actor", "mlp") == "hgnn":
                pack_graphs(batch, samples, self.args, joint=False)
            if getattr(self.args, "critic", "mlp") == "hgnn":
                pack_global_graphs(batch, samples)
            yield batch


def pack_joint_samples(samples):
    """按时隙拼接飞行和放置输入，并修正任务所属观测行号。"""
    agents = samples[0]["observations"].shape[0]
    names = ("observations", "flight", "flight_log_probs", "task_features",
             "available_actions", "placements", "placement_log_probs")
    if "keys" in samples[0]:
        names += ("keys", "command", "landing")
    batch = {name: torch.from_numpy(np.concatenate([s[name] for s in samples]))
             for name in names}
    batch["owners"] = torch.from_numpy(np.concatenate([
        s["owners"] + i * agents for i, s in enumerate(samples)
    ]))
    batch["states"] = torch.from_numpy(np.stack([s["state"] for s in samples]))
    if "keys" in samples[0]:
        batch["task_counts"] = torch.tensor([len(s["keys"]) for s in samples])
        batch["values"] = torch.tensor([[s["value"]] for s in samples])
        batch["dones"] = torch.tensor([[s["done"]] for s in samples], dtype=torch.float32)
    return batch


def pack_segments(samples):
    """按轨迹顺序拼接连续转移，每个环境步保留独立归属和下一状态。"""
    batch = pack_joint_samples(samples)
    for key in ("env_id", "episode", "local_episode", "slot", "version"):
        batch[key] = torch.tensor([s[key] for s in samples])
    batch["rewards"] = torch.tensor([[s["reward"]] for s in samples], dtype=torch.float32)
    batch["next_states"] = torch.from_numpy(np.stack([s["next_state"] for s in samples]))
    return batch


class JointRolloutBuffer(RolloutBuffer):
    """用同一批时隙样本组装飞行、放置和团队价值数据。"""

    def feed_forward_generator(self, advantages, rng):
        """按统一时隙索引打乱样本，并分别展开两类动作优势。"""
        size = len(self.samples) // self.args.num_mini_batch
        order = rng.permutation(len(self.samples))
        for start in range(0, size * self.args.num_mini_batch, size):
            indices = order[start:start + size]
            samples = [self.samples[index] for index in indices]
            agents = samples[0]["observations"].shape[0]
            task_counts = [len(sample["owners"]) for sample in samples]

            batch = pack_joint_samples(samples)
            batch["value_preds"] = torch.from_numpy(self.value_preds[indices])
            batch["returns"] = torch.from_numpy(self.returns[indices])
            batch["flight_advantages"] = torch.from_numpy(np.repeat(
                advantages[indices], agents, axis=0,
            ))
            batch["placement_advantages"] = torch.from_numpy(np.repeat(
                advantages[indices], task_counts, axis=0,
            ))
            if getattr(self.args, "flight_encoder", "mlp") == "hgnn":
                pack_flight_graphs(batch, samples)
            if getattr(self.args, "placement_actor", "mlp") == "hgnn":
                pack_graphs(batch, samples, self.args, joint=True)
            if getattr(self.args, "critic", "mlp") == "hgnn":
                pack_global_graphs(batch, samples)
            yield batch

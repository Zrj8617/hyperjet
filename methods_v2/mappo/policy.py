"""飞行与放置策略网络及集中式团队价值计算。"""

import math

import numpy as np
import torch
from torch import nn

from methods_v2.ers import sort_placements
from methods_v2.learning.distributions import Categorical, DiagGaussian, FixedNormal, FixedCategorical
from methods_v2.learning.networks import Critic, MLPBase
from methods_v2.hypergraph.hgnn import HypergraphEncoder, batch_graphs
from .features import TASK_COMMON_DIM


class FlightActor(nn.Module):
    """按配置共享飞行参数并输出二维连续动作。"""

    def __init__(self, observation_dim, uav_count, args):
        """创建飞行策略网络。"""
        super().__init__()
        self.mode = args.flight_actor
        self.uav_count = uav_count
        self.observation_mode = getattr(args, "observation_mode", "train")
        if self.mode == "per_uav":
            self.bases = nn.ModuleList([
                nn.Identity() if self.observation_mode == "raw" else MLPBase(observation_dim, args)
                for _ in range(uav_count)
            ])
            if self.observation_mode == "frozen":
                self.bases.requires_grad_(False)
            encoded_dim = observation_dim if self.observation_mode == "raw" else args.hidden_size
            self.flights = nn.ModuleList([
                DiagGaussian(encoded_dim, 2, args.gain) for _ in range(uav_count)
            ])
        else:
            inputs = observation_dim + uav_count if self.mode == "shared_id" else observation_dim
            self.base = nn.Identity() if self.observation_mode == "raw" else MLPBase(inputs, args)
            if self.observation_mode == "frozen":
                self.base.requires_grad_(False)
            encoded_dim = inputs if self.observation_mode == "raw" else args.hidden_size
            self.flight = DiagGaussian(encoded_dim, 2, args.gain)

    def forward(self, observations):
        """返回全部 UAV 的联合批量对角高斯分布。"""
        if self.mode == "per_uav":
            hidden = [base(observations[index::self.uav_count])
                      for index, base in enumerate(self.bases)]
            if self.observation_mode == "detach":
                hidden = [value.detach() for value in hidden]
            distributions = [flight(value) for flight, value in zip(self.flights, hidden)]
            return FixedNormal(
                torch.stack([distribution.mean for distribution in distributions], dim=1).reshape(-1, 2),
                torch.stack([distribution.stddev for distribution in distributions], dim=1).reshape(-1, 2),
            )
        inputs = observations
        if self.mode == "shared_id":
            identity = torch.eye(
                self.uav_count, dtype=observations.dtype, device=observations.device,
            ).repeat(observations.shape[0] // self.uav_count, 1)
            inputs = torch.cat((observations, identity), dim=-1)
        hidden = self.base(inputs)
        if self.observation_mode == "detach":
            hidden = hidden.detach()
        return self.flight(hidden)

    def log_std_values(self):
        """以 UAV × 两分量的统一形状返回 log_std。"""
        if self.mode == "per_uav":
            return torch.stack([flight.log_std for flight in self.flights])
        return self.flight.log_std.unsqueeze(0).expand(self.uav_count, -1)


class HypergraphFlightActor(nn.Module):
    """拼接本机超图表示与局部观测，输出共享飞行策略。"""

    def __init__(self, observation_dim, uav_count, args):
        """创建局部超图编码器和连续动作头。"""
        super().__init__()
        if args.flight_actor != "shared":
            raise ValueError("HGNN 飞行仅支持 shared 参数共享方式")
        self.uav_count = uav_count
        self.encoder = HypergraphEncoder(5, 3, TASK_COMMON_DIM, args.hidden_size,
                                         args.hypergraph["use_role_embedding"],
                                         args.hgnn_num_layers,
                                         getattr(args, "hgnn_relation_split", False),
                                         getattr(args, "hgnn_relation_nonlinear", False))
        self.base = MLPBase(observation_dim + args.hidden_size, args)
        self.flight = DiagGaussian(args.hidden_size, 2, args.gain)

    def prepare_graph(self, graphs, nodes):
        """在 CPU 预拼局部图及主 UAV 索引。"""
        graph, offsets = batch_graphs(graphs)
        return graph, torch.as_tensor(nodes, dtype=torch.long) + torch.tensor(offsets)

    def forward(self, observations, graph, nodes):
        """将主 UAV 的图表示与对应观测拼接后生成分布。"""
        hidden = self.encoder(graph)[nodes]
        return self.flight(self.base(torch.cat((observations, hidden), dim=-1)))

    def log_std_values(self):
        """以 UAV × 两分量返回飞行动作的 log_std。"""
        return self.flight.log_std.unsqueeze(0).expand(self.uav_count, -1)


class PlacementActor(nn.Module):
    """根据 UAV 局部观测和任务特征选择执行节点。"""

    def __init__(self, observation_dim, task_dim, args):
        """创建放置策略网络。"""
        super().__init__()
        self.observation_mode = getattr(args, "observation_mode", "train")
        self.base = (nn.Identity() if self.observation_mode == "raw"
                     else MLPBase(observation_dim, args))
        if self.observation_mode == "frozen":
            self.base.requires_grad_(False)
        encoded_dim = observation_dim if self.observation_mode == "raw" else args.hidden_size
        self.scorer = MLPBase(encoded_dim + task_dim, args)
        self.placement = Categorical(args.hidden_size, args.gain)

    def forward(self, observations, task_features, owners, available_actions):
        """按任务所属 UAV 取局部编码并对候选执行节点打分。"""
        if len(owners) == 0:
            return None
        hidden = self.base(observations)
        if self.observation_mode == "detach":
            hidden = hidden.detach()
        return self.score(hidden, task_features, owners, available_actions)

    def score(self, hidden, task_features, owners, available_actions):
        """按任务归属共享候选打分头。"""
        task_hidden = hidden.index_select(0, owners).unsqueeze(1).expand(
            -1, task_features.shape[1], -1,
        )
        scores = self.scorer(torch.cat((task_hidden, task_features), dim=-1))
        return self.placement(scores, available_actions)


def radial_scale(radius):
    """返回径向压缩系数，原点处取极限。"""
    return torch.where(radius < 1e-6, 1 - radius.square() / 3,
                       torch.tanh(radius) / radius.clamp_min(1e-6))


def radial_action(z):
    """按二维向量长度压缩到单位圆盘。"""
    return z * radial_scale(torch.linalg.vector_norm(z, dim=-1, keepdim=True))


def log_jacobian(z):
    """计算二维归一化飞行指令的对数雅可比行列式。"""
    r = torch.linalg.vector_norm(z, dim=-1)
    return 2 * (math.log(2) - r - nn.functional.softplus(-2 * r)) + radial_scale(r).log()


def flight_entropy(distribution):
    """按径向压缩的雅可比修正高斯熵。"""
    return distribution.entropy() + log_jacobian(distribution.rsample())


class JointActor(PlacementActor):
    """五机共享同一次观测编码，分别输出飞行分布和放置分布。"""

    def __init__(self, observation_dim, task_dim, args):
        super().__init__(observation_dim, task_dim, args)
        width = observation_dim if self.observation_mode == "raw" else args.hidden_size
        self.flight = DiagGaussian(width, 2, args.gain)

    def forward(self, observations, task_features, owners, available_actions):
        """空任务时仍生成全部飞行动作。"""
        hidden = self.base(observations)
        placement = self.score(hidden, task_features, owners, available_actions) if len(owners) else None
        return self.flight(hidden), placement


class HypergraphPlacementActor(nn.Module):
    """用局部异构超图编码任务与候选节点，再共享打分。"""

    def __init__(self, observation_dim, task_dim, args):
        """创建超图编码器和可直连局部观测的打分头。"""
        super().__init__()
        self.direct_obs = getattr(args, "placement_direct_obs", False)
        self.encoder = HypergraphEncoder(5, 3, TASK_COMMON_DIM, args.hidden_size,
                                         args.hypergraph["use_role_embedding"],
                                         args.hgnn_num_layers,
                                         getattr(args, "hgnn_relation_split", False),
                                         getattr(args, "hgnn_relation_nonlinear", False))
        if self.direct_obs:
            self.base = MLPBase(observation_dim, args)
        inputs = (args.hidden_size * 3 + task_dim if self.direct_obs
                  else args.hidden_size * 2 + task_dim - TASK_COMMON_DIM)
        self.scorer = MLPBase(inputs, args)
        self.placement = Categorical(args.hidden_size, args.gain)

    def forward(self, local_graphs, candidate_nodes, task_features, available_actions,
                observations=None, owners=None):
        """按逐图任务顺序输出候选分布，非法候选的表示强制为零。"""
        if len(task_features) == 0:
            return None
        graph, offsets = batch_graphs(local_graphs, device=task_features.device)
        shifts = torch.cat([torch.full((len(g.task_keys), 1), offset,
                                       dtype=torch.long, device=task_features.device)
                            for g, offset in zip(local_graphs, offsets)])
        valid = candidate_nodes >= 0
        indices = candidate_nodes.clamp_min(0) + shifts
        return self.forward_graph(graph, indices, valid, task_features, available_actions,
                                  observations, owners)

    def forward_graph(self, graph, indices, valid, task_features, available_actions,
                      observations=None, owners=None):
        """直接使用预拼图和候选索引完成放置打分。"""
        hidden = self.encoder(graph)
        candidates = hidden[indices] * valid.unsqueeze(-1)
        tasks = hidden[graph["task_nodes"]].unsqueeze(1).expand(-1, task_features.shape[1], -1)
        inputs = (tasks, candidates, task_features)
        if self.direct_obs:
            local = self.base(observations).index_select(0, owners).unsqueeze(1).expand(
                -1, task_features.shape[1], -1,
            )
            inputs = (local, *inputs)
        return self.placement(self.scorer(torch.cat(inputs, dim=-1)),
                              available_actions)


class HypergraphCritic(nn.Module):
    """编码全局图，按类型均值读出并结合动作前统计估计价值。"""

    def __init__(self, args):
        """创建可配层数的编码器和三类读出加五项统计的价值头。"""
        super().__init__()
        self.encoder = HypergraphEncoder(5, 3, TASK_COMMON_DIM, args.hidden_size,
                                         args.hypergraph["use_role_embedding"],
                                         args.hgnn_num_layers,
                                         getattr(args, "hgnn_relation_split", False),
                                         getattr(args, "hgnn_relation_nonlinear", False))
        self.value_head = Critic(args.hidden_size * 3 + 5, args)

    def forward(self, global_graphs, global_stats):
        """返回每张全局图的团队价值，无任务时任务均值为零。"""
        graph = self.prepare_graph(global_graphs)
        graph = {name: value.to(global_stats.device) if torch.is_tensor(value) else value
                 for name, value in graph.items()}
        return self.forward_graph(graph, global_stats)

    def prepare_graph(self, global_graphs):
        """在CPU预拼全局图和三类节点的读出索引。"""
        graph, _ = batch_graphs(global_graphs)
        for name in ("uav", "ue", "task"):
            counts = torch.tensor([len(getattr(g, name + "_indices")) for g in global_graphs])
            graph[name + "_counts"] = counts
            graph[name + "_groups"] = torch.repeat_interleave(
                torch.arange(len(global_graphs)), counts,
            )
        return graph

    def forward_graph(self, graph, global_stats):
        """用预拼图执行相同的197维价值读出。"""
        hidden = self.encoder(graph)
        pooled = []
        for name in ("uav", "ue", "task"):
            counts = graph[name + "_counts"]
            sums = hidden.new_zeros((len(counts), hidden.shape[1]))
            sums.index_add_(0, graph[name + "_groups"], hidden[graph[name + "_nodes"]])
            pooled.append(sums / counts.clamp_min(1).unsqueeze(1))
        return self.value_head(torch.cat((*pooled, global_stats), dim=-1))


def checkpoint_args(values):
    """为旧 checkpoint 补齐缺失的默认配置。"""
    from types import SimpleNamespace

    return SimpleNamespace(**(dict(flight="actor", placement="heft", user_info="full",
                                   placement_actor="mlp", placement_direct_obs=False,
                                   critic="mlp", device="cpu",
                                   hgnn_num_layers=1, hgnn_relation_split=False,
                                   hgnn_relation_nonlinear=False, flight_encoder="mlp",
                                   flight_chunk_size=512, observation_mode="train",
                                   reward_mode="delay", delay_count=60.0,
                                   flight_energy_ref=960.0) | values))


class Policy:
    """按策略组合创建 actor，并用集中式 critic 估计团队价值。"""

    def __init__(self, builder, args):
        """按当前飞行与放置模式创建策略网络。"""
        self.flight = args.flight
        self.flight_encoder = getattr(args, "flight_encoder", "mlp")
        self.flight_chunk_size = getattr(args, "flight_chunk_size", 512)
        flight_class = HypergraphFlightActor if self.flight_encoder == "hgnn" else FlightActor
        self.placement_mode = getattr(args, "placement_actor", "mlp")
        placement_class = HypergraphPlacementActor if self.placement_mode == "hgnn" else PlacementActor
        self.joint = self.flight == "actor" and args.placement == "actor"
        # actor + heft/heft_uav：飞行策略学习，放置策略使用规则方法。
        # follow + actor：飞行策略使用跟随规则，放置策略学习。
        # actor + actor：飞行和放置策略分别学习。
        if (self.flight, args.placement) not in (
            ("actor", "heft"), ("actor", "heft_uav"),
            ("follow", "actor"), ("actor", "actor"),
        ):
            raise ValueError("不支持当前飞行与放置策略组合")

        self.shared = getattr(args, "reward_mode", None) == "v1"
        self.separate = self.joint and not self.shared
        if self.shared:
            if not (self.joint and args.user_info == "full" and args.flight_actor == "shared"
                    and self.flight_encoder == self.placement_mode == args.critic == "mlp"
                    and args.observation_mode in ("raw", "train")):
                raise ValueError("V1 需要完整观测、共享双头 Actor 和 MLP Critic")
            self.actor = JointActor(builder.observation_dim, builder.task_dim, args)
        elif self.separate:
            # 联合模式分别创建飞行和放置 actor。
            self.flight_actor = flight_class(
                builder.observation_dim, builder.settings.uav.count, args,
            )
            self.placement_actor = placement_class(
                builder.observation_dim, builder.task_dim, args,
            )
        else:
            # 单 actor 模式只创建当前需要的网络。
            self.actor = (flight_class(builder.observation_dim, builder.settings.uav.count, args)
                          if self.flight == "actor" else
                          placement_class(builder.observation_dim, builder.task_dim, args))
        # 所有模式共用一个集中式 critic。
        self.critic_mode = getattr(args, "critic", "mlp")
        self.critic = (HypergraphCritic(args) if self.critic_mode == "hgnn"
                       else Critic(builder.state_dim, args))

    @torch.no_grad()
    def act(self, features, generator, deterministic=False, graph_inputs=None,
            global_graph=None, global_stats=None, flight_graphs=None, flight_nodes=None):
        """按策略模式生成环境动作、训练样本和团队价值。"""
        sample = {"observations": features.observations, "state": features.state}
        observations = torch.from_numpy(features.observations)
        flight_inputs = ()
        if self.flight == "actor" and self.flight_encoder == "hgnn":
            sample.update(flight_graphs=flight_graphs, flight_nodes=flight_nodes)
            actor = self.flight_actor if self.joint else self.actor
            flight_inputs = actor.prepare_graph(flight_graphs, flight_nodes)
        if self.critic_mode == "hgnn":
            value = self.critic([global_graph], torch.from_numpy(global_stats).unsqueeze(0)).item()
            sample.update(global_graph=global_graph, global_stats=global_stats)
        else:
            value = self.critic(torch.from_numpy(features.state).unsqueeze(0)).item()

        # 联合模式固定先采样飞行动作，再采样放置动作。
        if self.joint:
            if self.shared:
                flight_dist, placement_dist = self.actor(
                    observations, torch.from_numpy(features.task_features),
                    torch.from_numpy(features.owners), torch.from_numpy(features.available_actions),
                )
                sample.update(keys=np.asarray(features.keys, dtype=np.int64).reshape(-1, 2), value=value)
            else:
                flight_dist = self.flight_actor(observations, *flight_inputs)
            flight = flight_dist.mode() if deterministic else flight_dist.sample(generator)
            sample.update(
                flight=flight.numpy(),
                flight_log_probs=flight_dist.log_probs(flight).numpy(),
            )
            if self.shared:
                flight_action = radial_action(flight.double()).numpy()
                sample["command"] = flight_action
            else:
                flight_action = np.clip(sample["flight"], -1, 1).astype(np.float64)
        # 单 actor 飞行模式直接返回飞行动作。
        elif self.flight == "actor":
            distribution = self.actor(observations, *flight_inputs)
            flight = distribution.mode() if deterministic else distribution.sample(generator)
            sample.update(flight=flight.numpy(), log_probs=distribution.log_probs(flight).numpy())
            return np.clip(sample["flight"], -1, 1).astype(np.float64), sample, value

        sample.update(
            task_features=features.task_features,
            available_actions=features.available_actions,
            owners=features.owners,
        )
        # 单 actor 与联合模式共用放置动作的采样流程。
        placement_actor = self.placement_actor if self.separate else self.actor
        if self.placement_mode == "hgnn":
            sample.update(graph_inputs)
            placement_dist = None
            if len(features.keys):
                order = np.concatenate(graph_inputs["slot_task_indices"])
                inputs = {}
                if placement_actor.direct_obs:
                    inputs = dict(observations=observations,
                                  owners=torch.from_numpy(features.owners[order]))
                task_features = (features.task_features[order] if placement_actor.direct_obs
                                 else features.task_features[order, :, TASK_COMMON_DIM:])
                placement_dist = placement_actor(
                    graph_inputs["local_graphs"],
                    torch.from_numpy(np.concatenate(graph_inputs["candidate_nodes"])),
                    torch.from_numpy(task_features),
                    torch.from_numpy(features.available_actions[order]),
                    **inputs,
                )
                placement_dist = FixedCategorical(logits=placement_dist.logits[np.argsort(order)])
        elif not self.shared:
            placement_dist = placement_actor(
                observations,
                torch.from_numpy(features.task_features),
                torch.from_numpy(features.owners),
                torch.from_numpy(features.available_actions),
            )
        # 无待放置任务时保留空样本，不生成虚假动作。
        if placement_dist is None:
            sample.update(placements=np.empty((0, 1), dtype=np.int64))
            if self.joint:
                sample["placement_log_probs"] = np.empty((0, 1), dtype=np.float32)
            else:
                sample["log_probs"] = np.empty((0, 1), dtype=np.float32)
        else:
            actions = placement_dist.mode() if deterministic else placement_dist.sample(generator)
            if self.joint:
                sample.update(
                    placements=actions.numpy(),
                    placement_log_probs=placement_dist.log_probs(actions).numpy(),
                )
            else:
                sample.update(
                    placements=actions.numpy(),
                    log_probs=placement_dist.log_probs(actions).numpy(),
                )
        # 将候选索引转换为执行节点，并按 ERS 顺序整理环境动作。
        placements = [
            (key, None if action == 0 else int(action - 1))
            for key, action in zip(features.keys, sample["placements"].ravel())
        ]
        placements = sort_placements(placements, features.ranks)
        if self.joint:
            return (flight_action, placements), sample, value
        return placements, sample, value

    def evaluate_heads(self, batch, chunk_size):
        """共享编码一次，先返回飞行项，再分块返回各节点的概率和熵。"""
        hidden = self.actor.base(batch["observations"])
        flight = self.actor.flight(hidden)
        yield "flight", slice(None), flight.log_probs(batch["flight"]), flight_entropy(flight)
        for start in range(0, len(batch["owners"]), chunk_size):
            part = slice(start, start + chunk_size)
            dist = self.actor.score(hidden, batch["task_features"][part], batch["owners"][part],
                                    batch["available_actions"][part])
            yield "placement", part, dist.log_probs(batch["placements"][part]), dist.entropy()

    def evaluate_values(self, batch, start=None, end=None):
        """重算全部或指定时隙块的团队价值。"""
        if "critic_graphs" in batch:
            return self.critic.forward_graph(
                batch["critic_graphs"][(start, end)], batch["global_stats"][start:end],
            )
        if self.critic_mode == "hgnn":
            return self.critic(batch["global_graphs"][start:end], batch["global_stats"][start:end])
        return self.critic(batch["states"][start:end])

    def evaluate_flight_chunk(self, batch, start, end):
        """使用预拼局部图重算一个时隙块的飞行动作概率。"""
        actor = self.flight_actor if self.joint else self.actor
        graph, nodes = batch["flight_chunks"][(start, end)]
        distribution = actor(batch["observations"][start:end], graph, nodes)
        return distribution.log_probs(batch["flight"][start:end]), distribution.entropy()

    def evaluate_actions(self, batch):
        """重算飞行动作概率与熵，并计算团队价值。"""
        values = None if self.critic_mode == "hgnn" else self.critic(batch["states"])
        if self.shared:
            flight, placement = self.actor(batch["observations"], batch["task_features"],
                                           batch["owners"], batch["available_actions"])
            entropy = flight_entropy(flight)
            if placement is None:
                logs = values.new_empty((0, 1))
                entropies = values.new_empty(0)
            else:
                logs = placement.log_probs(batch["placements"])
                entropies = placement.entropy()
            return values, flight.log_probs(batch["flight"]), entropy.mean(), logs, entropies
        if self.joint:
            flight_dist = self.flight_actor(batch["observations"])
            return (
                values,
                flight_dist.log_probs(batch["flight"]),
                flight_dist.entropy().mean(),
            )

        if self.flight == "actor":
            distribution = self.actor(batch["observations"])
            actions = batch["flight"]
        else:
            if self.placement_mode == "hgnn":
                distribution = self.actor(
                    batch["local_graphs"], batch["candidate_nodes"], batch["task_features"],
                    batch["available_actions"],
                )
            else:
                distribution = self.actor(
                    batch["observations"], batch["task_features"],
                    batch["owners"], batch["available_actions"],
                )
            actions = batch["placements"]
        return values, distribution.log_probs(actions), distribution.entropy().mean()

    def evaluate_placement_chunk(self, batch, start, end, graph_start=None, graph_end=None):
        """按任务分块重算放置动作的对数概率与熵。"""
        if self.shared:
            dist = self.actor.score(self.actor.base(batch["observations"]), batch["task_features"][start:end],
                                    batch["owners"][start:end], batch["available_actions"][start:end])
            return dist.log_probs(batch["placements"][start:end]), dist.entropy()
        placement_actor = self.placement_actor if self.joint else self.actor
        inputs = {}
        if self.placement_mode == "hgnn" and placement_actor.direct_obs:
            if "placement_graphs" in batch:
                indices, owners = batch["placement_graphs"][(start, end)][3:]
            else:
                indices, owners = torch.unique(batch["owners"][start:end], return_inverse=True)
            inputs = dict(observations=batch["observations"].index_select(0, indices),
                          owners=owners)
        if "placement_graphs" in batch:
            graph, indices, valid = batch["placement_graphs"][(start, end)][:3]
            distribution = placement_actor.forward_graph(
                graph, indices, valid, batch["task_features"][start:end],
                batch["available_actions"][start:end],
                **inputs,
            )
            return distribution.log_probs(batch["placements"][start:end]), distribution.entropy()
        if "placement_chunks" in batch:
            distribution = placement_actor(
                batch["local_graphs"][graph_start:graph_end],
                batch["candidate_nodes"][start:end], batch["task_features"][start:end],
                batch["available_actions"][start:end],
                **inputs,
            )
            return distribution.log_probs(batch["placements"][start:end]), distribution.entropy()
        distribution = placement_actor(
            batch["observations"],
            batch["task_features"][start:end],
            batch["owners"][start:end],
            batch["available_actions"][start:end],
        )
        actions = batch["placements"][start:end]
        return distribution.log_probs(actions), distribution.entropy()

    def prepare_batch(self, batch, critic_chunk_size):
        """在CPU按既有分块预拼训练图，供整批一次搬到GPU。"""
        graphs = []
        if "flight_graphs" in batch:
            actor = self.flight_actor if self.joint else self.actor
            agents = actor.uav_count
            batch["flight_chunks"] = {}
            for start in range(0, len(batch["returns"]), self.flight_chunk_size):
                end = min(start + self.flight_chunk_size, len(batch["returns"]))
                first, last = start * agents, end * agents
                graph, nodes = actor.prepare_graph(batch["flight_graphs"][first:last],
                                                   batch["flight_nodes"][first:last])
                batch["flight_chunks"][(first, last)] = graph, nodes
                graphs.append(graph)
            del batch["flight_graphs"], batch["flight_nodes"]
        if "placement_chunks" in batch:
            actor = self.placement_actor if self.joint else self.actor
            batch["placement_graphs"] = {}
            for first, last, start, end in batch["placement_chunks"]:
                local = batch["local_graphs"][first:last]
                graph, offsets = batch_graphs(local)
                shifts = torch.cat([torch.full((len(g.task_keys), 1), offset, dtype=torch.long)
                                    for g, offset in zip(local, offsets)])
                candidates = batch["candidate_nodes"][start:end]
                packed = (
                    graph, candidates.clamp_min(0) + shifts, candidates >= 0,
                )
                if actor.direct_obs:
                    indices, owners = torch.unique(batch["owners"][start:end], return_inverse=True)
                    packed += (indices, owners)
                batch["placement_graphs"][(start, end)] = packed
                graphs.append(graph)
            batch["local_graphs"] = []
        if "global_graphs" in batch:
            batch["critic_graphs"] = {}
            for start in range(0, len(batch["returns"]), critic_chunk_size):
                end = min(start + critic_chunk_size, len(batch["returns"]))
                graph = self.critic.prepare_graph(batch["global_graphs"][start:end])
                batch["critic_graphs"][(start, end)] = graph
                graphs.append(graph)
            batch["global_graphs"] = []
        for graph in graphs:
            for name in ("incidence_nodes", "incidence_edges", "incidence_roles"):
                del graph[name]

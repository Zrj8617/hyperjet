"""飞行与放置策略网络及集中式团队价值计算。"""

import numpy as np
import torch
from torch import nn

from methods_v2.ers import sort_placements
from methods_v2.learning.distributions import Categorical, DiagGaussian, FixedNormal
from methods_v2.learning.networks import Critic, MLPBase


class FlightActor(nn.Module):
    """按配置共享飞行参数并输出二维连续动作。"""

    def __init__(self, observation_dim, uav_count, args):
        """创建飞行策略网络。"""
        super().__init__()
        self.mode = args.flight_actor
        self.uav_count = uav_count
        if self.mode == "per_uav":
            self.bases = nn.ModuleList([
                MLPBase(observation_dim, args) for _ in range(uav_count)
            ])
            self.flights = nn.ModuleList([
                DiagGaussian(args.hidden_size, 2, args.gain) for _ in range(uav_count)
            ])
        else:
            inputs = observation_dim + uav_count if self.mode == "shared_id" else observation_dim
            self.base = MLPBase(inputs, args)
            self.flight = DiagGaussian(args.hidden_size, 2, args.gain)

    def forward(self, observations):
        """返回全部 UAV 的联合批量对角高斯分布。"""
        if self.mode == "per_uav":
            distributions = [
                flight(base(observations[index::self.uav_count]))
                for index, (base, flight) in enumerate(zip(self.bases, self.flights))
            ]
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
        return self.flight(self.base(inputs))

    def log_std_values(self):
        """以 UAV × 两分量的统一形状返回 log_std。"""
        if self.mode == "per_uav":
            return torch.stack([flight.log_std for flight in self.flights])
        return self.flight.log_std.unsqueeze(0).expand(self.uav_count, -1)


class PlacementActor(nn.Module):
    """根据 UAV 局部观测和任务特征选择执行节点。"""

    def __init__(self, observation_dim, task_dim, args):
        """创建放置策略网络。"""
        super().__init__()
        self.base = MLPBase(observation_dim, args)
        self.scorer = MLPBase(args.hidden_size + task_dim, args)
        self.placement = Categorical(args.hidden_size, args.gain)

    def forward(self, observations, task_features, owners, available_actions):
        """按任务所属 UAV 取局部编码并对候选执行节点打分。"""
        if len(owners) == 0:
            return None
        hidden = self.base(observations)
        task_hidden = hidden.index_select(0, owners).unsqueeze(1).expand(
            -1, task_features.shape[1], -1,
        )
        scores = self.scorer(torch.cat((task_hidden, task_features), dim=-1))
        return self.placement(scores, available_actions)


def checkpoint_args(values):
    """为旧 checkpoint 补齐缺失的默认配置。"""
    from types import SimpleNamespace

    return SimpleNamespace(**(dict(flight="actor", placement="heft", user_info="full") | values))


class Policy:
    """按策略组合创建 actor，并用集中式 critic 估计团队价值。"""

    def __init__(self, builder, args):
        """按当前飞行与放置模式创建策略网络。"""
        self.flight = args.flight
        self.joint = self.flight == "actor" and args.placement == "actor"
        # actor + heft/heft_uav：飞行策略学习，放置策略使用规则方法。
        # follow + actor：飞行策略使用跟随规则，放置策略学习。
        # actor + actor：飞行和放置策略分别学习。
        if (self.flight, args.placement) not in (
            ("actor", "heft"), ("actor", "heft_uav"),
            ("follow", "actor"), ("actor", "actor"),
        ):
            raise ValueError("不支持当前飞行与放置策略组合")

        if self.joint:
            # 联合模式分别创建飞行和放置 actor。
            self.flight_actor = FlightActor(
                builder.observation_dim, builder.settings.uav.count, args,
            )
            self.placement_actor = PlacementActor(
                builder.observation_dim, builder.task_dim, args,
            )
        else:
            # 单 actor 模式只创建当前需要的网络。
            self.actor = (FlightActor(builder.observation_dim, builder.settings.uav.count, args)
                          if self.flight == "actor" else
                          PlacementActor(builder.observation_dim, builder.task_dim, args))
        # 所有模式共用一个集中式 critic。
        self.critic = Critic(builder.state_dim, args)

    @torch.no_grad()
    def act(self, features, generator, deterministic=False):
        """按策略模式生成环境动作、训练样本和团队价值。"""
        sample = {"observations": features.observations, "state": features.state}
        observations = torch.from_numpy(features.observations)
        value = self.critic(torch.from_numpy(features.state).unsqueeze(0)).item()

        # 联合模式固定先采样飞行动作，再采样放置动作。
        if self.joint:
            flight_dist = self.flight_actor(observations)
            flight = flight_dist.mode() if deterministic else flight_dist.sample(generator)
            sample.update(
                flight=flight.numpy(),
                flight_log_probs=flight_dist.log_probs(flight).numpy(),
            )
            flight_action = np.clip(sample["flight"], -1, 1).astype(np.float64)
        # 单 actor 飞行模式直接返回飞行动作。
        elif self.flight == "actor":
            distribution = self.actor(observations)
            flight = distribution.mode() if deterministic else distribution.sample(generator)
            sample.update(flight=flight.numpy(), log_probs=distribution.log_probs(flight).numpy())
            return np.clip(sample["flight"], -1, 1).astype(np.float64), sample, value

        sample.update(
            task_features=features.task_features,
            available_actions=features.available_actions,
            owners=features.owners,
        )
        # 单 actor 与联合模式共用放置动作的采样流程。
        placement_actor = self.placement_actor if self.joint else self.actor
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

    def evaluate_actions(self, batch):
        """重算飞行动作概率与熵，并计算团队价值。"""
        values = self.critic(batch["states"])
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
            distribution = self.actor(
                batch["observations"], batch["task_features"],
                batch["owners"], batch["available_actions"],
            )
            actions = batch["placements"]
        return values, distribution.log_probs(actions), distribution.entropy().mean()

    def evaluate_placement_chunk(self, batch, start, end):
        """按任务分块重算放置动作的对数概率与熵。"""
        placement_actor = self.placement_actor if self.joint else self.actor
        distribution = placement_actor(
            batch["observations"],
            batch["task_features"][start:end],
            batch["owners"][start:end],
            batch["available_actions"][start:end],
        )
        actions = batch["placements"][start:end]
        return distribution.log_probs(actions), distribution.entropy()

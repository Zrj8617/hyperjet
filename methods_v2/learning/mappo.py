"""管理 MAPPO 的策略优化、集中式价值损失和训练性能统计。"""

from time import perf_counter

import torch
from torch import nn

from .profiling import process_memory
from .valuenorm import ValueNorm


# PPO 与 Huber 损失公式沿用 on-policy algorithms/r_mappo/r_mappo.py、utils/util.py，
# 对应 commit de66d7a，MIT 许可见 LICENSE。


def huber_loss(error, delta):
    """计算 Huber 价值误差。"""
    a = (abs(error) <= delta).float()
    b = (abs(error) > delta).float()
    return a * error ** 2 / 2 + b * delta * (abs(error) - delta / 2)


class MAPPO:
    """管理单 actor 或双 actor 的裁剪 PPO 更新。"""

    def __init__(self, policy, args):
        """创建 actor、critic 优化器和价值归一化器。"""
        self.policy, self.args = policy, args
        self.joint = getattr(policy, "joint", False)
        self.placement_chunk_size = getattr(args, "placement_chunk_size", 65536)
        self.value_normalizer = ValueNorm(1)

        if self.joint:
            self.flight_optimizer = torch.optim.Adam(
                policy.flight_actor.parameters(), lr=args.lr,
                eps=args.opti_eps, weight_decay=args.weight_decay,
            )
            self.placement_optimizer = torch.optim.Adam(
                policy.placement_actor.parameters(), lr=args.lr,
                eps=args.opti_eps, weight_decay=args.weight_decay,
            )
        else:
            self.actor_optimizer = torch.optim.Adam(
                policy.actor.parameters(), lr=args.lr,
                eps=args.opti_eps, weight_decay=args.weight_decay,
            )

        self.critic_optimizer = torch.optim.Adam(
            policy.critic.parameters(), lr=args.critic_lr,
            eps=args.opti_eps, weight_decay=args.weight_decay,
        )

    def cal_value_loss(self, values, predictions, returns):
        """每个 minibatch 更新一次 ValueNorm，并计算裁剪价值损失。"""
        clipped = predictions + (values - predictions).clamp(
            -self.args.clip_param, self.args.clip_param,
        )
        self.value_normalizer.update(returns)
        targets = self.value_normalizer.normalize(returns)
        return torch.max(
            huber_loss(targets - values, self.args.huber_delta),
            huber_loss(targets - clipped, self.args.huber_delta),
        ).mean()

    def ppo_update_full(self, batch):
        """对完整 actor batch 更新策略，并更新一次集中式 critic。"""
        forward_started = perf_counter()
        values, log_probs, entropy = self.policy.evaluate_actions(batch)
        log_ratio = log_probs - batch["log_probs"]
        ratios = torch.exp(log_ratio)
        surr1 = ratios * batch["advantages"]
        surr2 = ratios.clamp(
            1.0 - self.args.clip_param, 1.0 + self.args.clip_param,
        ) * batch["advantages"]
        policy_loss = -torch.min(surr1, surr2).sum(dim=-1, keepdim=True).mean()
        forward_s = perf_counter() - forward_started
        forward_memory = process_memory()

        self.actor_optimizer.zero_grad()
        backward_started = perf_counter()
        (policy_loss - entropy * self.args.entropy_coef).backward()
        backward_s = perf_counter() - backward_started
        backward_memory = process_memory()

        optimizer_started = perf_counter()
        actor_norm = nn.utils.clip_grad_norm_(
            self.policy.actor.parameters(), self.args.max_grad_norm,
        )
        self.actor_optimizer.step()
        optimizer_s = perf_counter() - optimizer_started
        optimizer_memory = process_memory()

        value_forward_started = perf_counter()
        value_loss = self.cal_value_loss(values, batch["value_preds"], batch["returns"])
        forward_s += perf_counter() - value_forward_started
        value_forward_memory = process_memory()

        self.critic_optimizer.zero_grad()
        critic_backward_started = perf_counter()
        (value_loss * self.args.value_loss_coef).backward()
        backward_s += perf_counter() - critic_backward_started
        critic_backward_memory = process_memory()

        critic_optimizer_started = perf_counter()
        critic_norm = nn.utils.clip_grad_norm_(
            self.policy.critic.parameters(), self.args.max_grad_norm,
        )
        self.critic_optimizer.step()
        optimizer_s += perf_counter() - critic_optimizer_started
        critic_optimizer_memory = process_memory()

        losses = dict(
            value_loss=value_loss.item(),
            policy_loss=policy_loss.item(),
            entropy=entropy.item(),
            approx_kl=((ratios - 1) - log_ratio).mean().item(),
            clip_fraction=((ratios - 1).abs() > self.args.clip_param).float().mean().item(),
            actor_grad_norm=actor_norm.item(),
            critic_grad_norm=critic_norm.item(),
        )
        profile = dict(
            forward_s=forward_s,
            backward_s=backward_s,
            optimizer_s=optimizer_s,
            forward_rss_mb=max(forward_memory["rss_mb"], value_forward_memory["rss_mb"]),
            backward_rss_mb=max(backward_memory["rss_mb"], critic_backward_memory["rss_mb"]),
            optimizer_rss_mb=max(optimizer_memory["rss_mb"], critic_optimizer_memory["rss_mb"]),
            peak_rss_mb=max(
                forward_memory["peak_rss_mb"], backward_memory["peak_rss_mb"],
                optimizer_memory["peak_rss_mb"], value_forward_memory["peak_rss_mb"],
                critic_backward_memory["peak_rss_mb"], critic_optimizer_memory["peak_rss_mb"],
            ),
        )
        return losses, profile

    def ppo_update_placement(self, batch):
        """按任务总数加权累积放置 actor 梯度，每轮只更新一次。"""
        total_tasks = len(batch["placements"])
        forward_s = backward_s = optimizer_s = 0.0
        policy_loss_total = entropy_total = approx_kl_total = clip_fraction_total = 0.0
        initial_memory = process_memory()
        forward_rss_mb = backward_rss_mb = optimizer_rss_mb = initial_memory["rss_mb"]
        peak_rss_mb = initial_memory["peak_rss_mb"]

        self.actor_optimizer.zero_grad()
        for start in range(0, total_tasks, self.placement_chunk_size):
            end = min(start + self.placement_chunk_size, total_tasks)
            forward_started = perf_counter()
            log_probs, entropies = self.policy.evaluate_placement_chunk(batch, start, end)
            log_ratio = log_probs - batch["log_probs"][start:end]
            ratios = torch.exp(log_ratio)
            advantages = batch["advantages"][start:end]
            surr1 = ratios * advantages
            surr2 = ratios.clamp(
                1.0 - self.args.clip_param, 1.0 + self.args.clip_param,
            ) * advantages
            policy_loss = -torch.min(surr1, surr2).sum() / total_tasks
            entropy = entropies.sum() / total_tasks
            forward_s += perf_counter() - forward_started
            memory = process_memory()
            forward_rss_mb = max(forward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            backward_started = perf_counter()
            (policy_loss - entropy * self.args.entropy_coef).backward()
            backward_s += perf_counter() - backward_started
            memory = process_memory()
            backward_rss_mb = max(backward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            policy_loss_total += policy_loss.item()
            entropy_total += entropy.item()
            approx_kl_total += (((ratios - 1) - log_ratio).sum() / total_tasks).item()
            clip_fraction_total += (
                ((ratios - 1).abs() > self.args.clip_param).float().sum() / total_tasks
            ).item()
            del log_probs, entropies, log_ratio, ratios, advantages
            del surr1, surr2, policy_loss, entropy

        optimizer_started = perf_counter()
        actor_norm = nn.utils.clip_grad_norm_(
            self.policy.actor.parameters(), self.args.max_grad_norm,
        )
        self.actor_optimizer.step()
        optimizer_s += perf_counter() - optimizer_started
        memory = process_memory()
        optimizer_rss_mb = max(optimizer_rss_mb, memory["rss_mb"])
        peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        value_forward_started = perf_counter()
        values = self.policy.critic(batch["states"])
        value_loss = self.cal_value_loss(values, batch["value_preds"], batch["returns"])
        forward_s += perf_counter() - value_forward_started
        memory = process_memory()
        forward_rss_mb = max(forward_rss_mb, memory["rss_mb"])
        peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        self.critic_optimizer.zero_grad()
        backward_started = perf_counter()
        (value_loss * self.args.value_loss_coef).backward()
        backward_s += perf_counter() - backward_started
        memory = process_memory()
        backward_rss_mb = max(backward_rss_mb, memory["rss_mb"])
        peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        optimizer_started = perf_counter()
        critic_norm = nn.utils.clip_grad_norm_(
            self.policy.critic.parameters(), self.args.max_grad_norm,
        )
        self.critic_optimizer.step()
        optimizer_s += perf_counter() - optimizer_started
        memory = process_memory()
        optimizer_rss_mb = max(optimizer_rss_mb, memory["rss_mb"])
        peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        losses = dict(
            value_loss=value_loss.item(),
            policy_loss=policy_loss_total,
            entropy=entropy_total,
            approx_kl=approx_kl_total,
            clip_fraction=clip_fraction_total,
            actor_grad_norm=actor_norm.item(),
            critic_grad_norm=critic_norm.item(),
        )
        profile = dict(
            forward_s=forward_s,
            backward_s=backward_s,
            optimizer_s=optimizer_s,
            forward_rss_mb=forward_rss_mb,
            backward_rss_mb=backward_rss_mb,
            optimizer_rss_mb=optimizer_rss_mb,
            peak_rss_mb=peak_rss_mb,
        )
        return losses, profile

    def ppo_update_joint(self, batch):
        """分别更新飞行和放置 actor，并对团队价值只更新一次 critic。"""
        forward_s = backward_s = optimizer_s = 0.0
        initial_memory = process_memory()
        forward_rss_mb = backward_rss_mb = optimizer_rss_mb = initial_memory["rss_mb"]
        peak_rss_mb = initial_memory["peak_rss_mb"]

        # 飞行 actor 使用完整 UAV batch 更新。
        forward_started = perf_counter()
        values, flight_log_probs, flight_entropy = self.policy.evaluate_actions(batch)
        flight_log_ratio = flight_log_probs - batch["flight_log_probs"]
        flight_ratios = torch.exp(flight_log_ratio)
        flight_surr1 = flight_ratios * batch["flight_advantages"]
        flight_surr2 = flight_ratios.clamp(
            1.0 - self.args.clip_param, 1.0 + self.args.clip_param,
        ) * batch["flight_advantages"]
        flight_policy_loss = -torch.min(
            flight_surr1, flight_surr2,
        ).sum(dim=-1, keepdim=True).mean()
        forward_s += perf_counter() - forward_started
        memory = process_memory()
        forward_rss_mb = max(forward_rss_mb, memory["rss_mb"])
        peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        self.flight_optimizer.zero_grad()
        backward_started = perf_counter()
        (flight_policy_loss - flight_entropy * self.args.entropy_coef).backward()
        backward_s += perf_counter() - backward_started
        memory = process_memory()
        backward_rss_mb = max(backward_rss_mb, memory["rss_mb"])
        peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        optimizer_started = perf_counter()
        flight_norm = nn.utils.clip_grad_norm_(
            self.policy.flight_actor.parameters(), self.args.max_grad_norm,
        )
        self.flight_optimizer.step()
        optimizer_s += perf_counter() - optimizer_started
        memory = process_memory()
        optimizer_rss_mb = max(optimizer_rss_mb, memory["rss_mb"])
        peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        # 放置 actor 按任务数分块累积梯度，整个 minibatch 只更新一次。
        total_tasks = len(batch["placements"])
        placement_policy_loss = 0.0
        placement_entropy = 0.0
        placement_approx_kl = 0.0
        placement_clip_fraction = 0.0
        placement_norm = 0.0

        self.placement_optimizer.zero_grad()
        for start in range(0, total_tasks, self.placement_chunk_size):
            end = min(start + self.placement_chunk_size, total_tasks)
            forward_started = perf_counter()
            log_probs, entropies = self.policy.evaluate_placement_chunk(batch, start, end)
            log_ratio = log_probs - batch["placement_log_probs"][start:end]
            ratios = torch.exp(log_ratio)
            advantages = batch["placement_advantages"][start:end]
            surr1 = ratios * advantages
            surr2 = ratios.clamp(
                1.0 - self.args.clip_param, 1.0 + self.args.clip_param,
            ) * advantages
            chunk_policy_loss = -torch.min(surr1, surr2).sum() / total_tasks
            chunk_entropy = entropies.sum() / total_tasks
            forward_s += perf_counter() - forward_started
            memory = process_memory()
            forward_rss_mb = max(forward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            backward_started = perf_counter()
            (chunk_policy_loss - chunk_entropy * self.args.entropy_coef).backward()
            backward_s += perf_counter() - backward_started
            memory = process_memory()
            backward_rss_mb = max(backward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            placement_policy_loss += chunk_policy_loss.item()
            placement_entropy += chunk_entropy.item()
            placement_approx_kl += (
                (((ratios - 1) - log_ratio).sum() / total_tasks).item()
            )
            placement_clip_fraction += (
                ((ratios - 1).abs() > self.args.clip_param).float().sum() / total_tasks
            ).item()
            del log_probs, entropies, log_ratio, ratios, advantages
            del surr1, surr2, chunk_policy_loss, chunk_entropy

        if total_tasks > 0:
            optimizer_started = perf_counter()
            placement_norm = nn.utils.clip_grad_norm_(
                self.policy.placement_actor.parameters(), self.args.max_grad_norm,
            ).item()
            self.placement_optimizer.step()
            optimizer_s += perf_counter() - optimizer_started
            memory = process_memory()
            optimizer_rss_mb = max(optimizer_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        # 两个 actor 更新完成后，团队价值只计算、反向传播和更新一次。
        value_forward_started = perf_counter()
        value_loss = self.cal_value_loss(values, batch["value_preds"], batch["returns"])
        forward_s += perf_counter() - value_forward_started
        memory = process_memory()
        forward_rss_mb = max(forward_rss_mb, memory["rss_mb"])
        peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        self.critic_optimizer.zero_grad()
        backward_started = perf_counter()
        (value_loss * self.args.value_loss_coef).backward()
        backward_s += perf_counter() - backward_started
        memory = process_memory()
        backward_rss_mb = max(backward_rss_mb, memory["rss_mb"])
        peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        optimizer_started = perf_counter()
        critic_norm = nn.utils.clip_grad_norm_(
            self.policy.critic.parameters(), self.args.max_grad_norm,
        )
        self.critic_optimizer.step()
        optimizer_s += perf_counter() - optimizer_started
        memory = process_memory()
        optimizer_rss_mb = max(optimizer_rss_mb, memory["rss_mb"])
        peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        losses = dict(
            value_loss=value_loss.item(),
            flight_policy_loss=flight_policy_loss.item(),
            flight_entropy=flight_entropy.item(),
            flight_approx_kl=((flight_ratios - 1) - flight_log_ratio).mean().item(),
            flight_clip_fraction=(
                (flight_ratios - 1).abs() > self.args.clip_param
            ).float().mean().item(),
            flight_grad_norm=flight_norm.item(),
            placement_policy_loss=placement_policy_loss,
            placement_entropy=placement_entropy,
            placement_approx_kl=placement_approx_kl,
            placement_clip_fraction=placement_clip_fraction,
            placement_grad_norm=placement_norm,
            placement_update_skipped=float(total_tasks == 0),
            critic_grad_norm=critic_norm.item(),
        )
        profile = dict(
            forward_s=forward_s,
            backward_s=backward_s,
            optimizer_s=optimizer_s,
            forward_rss_mb=forward_rss_mb,
            backward_rss_mb=backward_rss_mb,
            optimizer_rss_mb=optimizer_rss_mb,
            peak_rss_mb=peak_rss_mb,
        )
        return losses, profile

    def ppo_update(self, batch):
        """按训练模式选择完整更新、放置分块更新或双 actor 更新。"""
        if self.joint:
            return self.ppo_update_joint(batch)
        if self.policy.flight == "follow":
            return self.ppo_update_placement(batch)
        return self.ppo_update_full(batch)

    def train(self, buffer, rng):
        """归一化团队优势、释放原始缓存，再执行多轮 PPO minibatch 更新。"""
        if self.joint:
            self.policy.flight_actor.train()
            self.policy.placement_actor.train()
        else:
            self.policy.actor.train()
        self.policy.critic.train()

        training_start_memory = process_memory()
        buffer.compute_returns(self.value_normalizer)
        advantages = buffer.returns - self.value_normalizer.denormalize(buffer.value_preds)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)
        totals, profile_totals = {}, {
            name: 0.0 for name in ("packing_s", "forward_s", "backward_s", "optimizer_s")
        }
        profile_maxima = {
            name: training_start_memory["rss_mb"]
            for name in (
                "packing_rss_mb", "forward_rss_mb", "backward_rss_mb", "optimizer_rss_mb",
            )
        }
        profile_peak_rss_mb = training_start_memory["peak_rss_mb"]
        sample_count = len(buffer.samples)
        packing_started = perf_counter()
        batches = tuple(buffer.feed_forward_generator(advantages, rng))
        profile_totals["packing_s"] = perf_counter() - packing_started
        packing_memory = process_memory()
        profile_maxima["packing_rss_mb"] = max(
            profile_maxima["packing_rss_mb"], packing_memory["rss_mb"],
        )
        profile_peak_rss_mb = max(profile_peak_rss_mb, packing_memory["peak_rss_mb"])
        buffer.release_training_storage()
        del advantages
        post_release_memory = process_memory()

        for epoch in range(self.args.ppo_epoch):
            if epoch > 0:
                # 保持与旧实现相同的 RNG 消耗；单 minibatch 下顺序不改变批统计。
                rng.permutation(sample_count)
            for batch in batches:
                losses, profile = self.ppo_update(batch)
                for key, value in losses.items():
                    totals[key] = totals.get(key, 0.0) + value
                for key in ("forward_s", "backward_s", "optimizer_s"):
                    profile_totals[key] += profile[key]
                for key in ("forward_rss_mb", "backward_rss_mb", "optimizer_rss_mb"):
                    profile_maxima[key] = max(profile_maxima[key], profile[key])
                profile_peak_rss_mb = max(profile_peak_rss_mb, profile["peak_rss_mb"])

        training_end_memory = process_memory()
        divisor = self.args.ppo_epoch * self.args.num_mini_batch
        return (
            {key: value / divisor for key, value in totals.items()}
            | profile_totals
            | profile_maxima
            | {
                "training_start_rss_mb": training_start_memory["rss_mb"],
                "post_release_rss_mb": post_release_memory["rss_mb"],
                "training_end_rss_mb": training_end_memory["rss_mb"],
                "training_peak_rss_mb": max(
                    profile_peak_rss_mb, training_end_memory["peak_rss_mb"],
                ),
            }
        )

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


def _scalar(value):
    """CPU沿用原标量统计，GPU诊断延迟到整批更新后读取。"""
    return (value.detach() if value.is_cuda else value.item()) if torch.is_tensor(value) else value


def _move_batch(value, device):
    """在多轮更新之前一次搬运整批及预拼图张量。"""
    if torch.is_tensor(value):
        return value.pin_memory().to(device, non_blocking=True)
    if isinstance(value, dict):
        return {name: _move_batch(item, device) for name, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_move_batch(item, device) for item in value)
    return value


def placement_weights(owners, average):
    """按全批动作数或非空机步数给每个节点计权。"""
    if average == "action":
        return torch.ones_like(owners, dtype=torch.float32) / len(owners)
    if average == "owner":
        counts = torch.bincount(owners)
        return 1.0 / (counts.count_nonzero() * counts[owners])
    raise ValueError("卸载平均方式须为 action 或 owner")


def action_terms(logs, old, advantages, entropy, weights, clip):
    """逐动作裁剪，再按同一权重汇总损失、熵和裁剪比例。"""
    ratio = (logs - old).flatten().exp()
    adv = advantages.flatten()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    loss = -torch.minimum(ratio * adv, clipped * adv)
    return torch.stack(((loss * weights).sum(), (entropy * weights).sum(),
                        ((ratio != clipped) * weights).sum(), (ratio - 1).abs().max()))


class MAPPO:
    """管理单 actor 或双 actor 的裁剪 PPO 更新。"""

    def __init__(self, policy, args):
        """创建 actor、critic 优化器和价值归一化器。"""
        self.policy, self.args = policy, args
        self.joint = getattr(policy, "joint", False)
        self.shared = getattr(policy, "shared", False)
        self.placement_chunk_size = getattr(args, "placement_chunk_size", 16384)
        self.critic_chunk_size = getattr(args, "critic_chunk_size", 512)
        self.value_normalizer = ValueNorm(1)
        self.device = torch.device(getattr(args, "device", "cpu"))
        self._gpu_active = False
        self._events = []
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        if self.joint and not self.shared:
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

    def _move_models(self, device):
        models = ([self.policy.flight_actor, self.policy.placement_actor] if self.joint and not self.shared
                  else [self.policy.actor])
        optimizers = ([self.flight_optimizer, self.placement_optimizer] if self.joint and not self.shared
                      else [self.actor_optimizer])
        for model in (*models, self.policy.critic, self.value_normalizer):
            model.to(device)
        for optimizer in (*optimizers, self.critic_optimizer):
            if device.type == "cuda":
                for group in optimizer.param_groups:
                    group["foreach"] = False
                    if self.shared:
                        group["capturable"] = True
            for state in optimizer.state.values():
                for name, value in state.items():
                    if torch.is_tensor(value) and (self.shared or name != "step"):
                        state[name] = value.to(device)

    def _start_timer(self):
        if not self._gpu_active:
            return perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def _stop_timer(self, started, stage):
        if not self._gpu_active:
            return perf_counter() - started
        ended = torch.cuda.Event(enable_timing=True)
        ended.record()
        self._events.append((stage, started, ended))
        return 0.0

    def cal_value_loss(self, values, predictions, returns, update_stats=True):
        """计算裁剪价值损失，可复用调用方已更新的归一化统计。"""
        clipped = predictions + (values - predictions).clamp(
            -self.args.clip_param, self.args.clip_param,
        )
        if update_stats:
            self.value_normalizer.update(returns)
        targets = self.value_normalizer.normalize(returns)
        return torch.max(
            huber_loss(targets - values, self.args.huber_delta),
            huber_loss(targets - clipped, self.args.huber_delta),
        ).mean()

    def update_graph_critic(self, batch):
        """每批更新一次 ValueNorm，按时隙分块累积价值梯度并统一更新。"""
        started = self._start_timer()
        returns = batch["returns"]
        if not batch.get("replay", False):
            self.value_normalizer.update(returns)
        targets = self.value_normalizer.normalize(returns)
        total = len(returns)
        value_loss = targets.new_zeros(())
        profile = dict(forward_s=self._stop_timer(started, "forward"), backward_s=0.0, optimizer_s=0.0)
        memory = process_memory()
        for stage in ("forward", "backward", "optimizer"):
            profile[stage + "_memory"] = dict(memory)
        self.critic_optimizer.zero_grad()
        for start in range(0, total, self.critic_chunk_size):
            end = min(start + self.critic_chunk_size, total)
            started = self._start_timer()
            values = self.policy.evaluate_values(batch, start, end)
            predictions = batch["value_preds"][start:end]
            clipped = predictions + (values - predictions).clamp(
                -self.args.clip_param, self.args.clip_param,
            )
            loss = torch.max(
                huber_loss(targets[start:end] - values, self.args.huber_delta),
                huber_loss(targets[start:end] - clipped, self.args.huber_delta),
            ).sum() / total
            profile["forward_s"] += self._stop_timer(started, "forward")
            memory = process_memory()
            for key in memory:
                profile["forward_memory"][key] = max(profile["forward_memory"][key], memory[key])
            started = self._start_timer()
            (loss * self.args.value_loss_coef).backward()
            profile["backward_s"] += self._stop_timer(started, "backward")
            memory = process_memory()
            for key in memory:
                profile["backward_memory"][key] = max(profile["backward_memory"][key], memory[key])
            value_loss += loss.detach()
            del values, predictions, clipped, loss
        started = self._start_timer()
        critic_norm = nn.utils.clip_grad_norm_(
            self.policy.critic.parameters(), self.args.max_grad_norm,
        )
        self.critic_optimizer.step()
        profile["optimizer_s"] = self._stop_timer(started, "optimizer")
        profile["optimizer_memory"] = process_memory()
        return value_loss, critic_norm, profile

    def update_flight_actor(self, batch):
        """按时隙块累积飞行梯度，按全部 UAV 动作数归一化。"""
        actor = self.policy.flight_actor if self.joint else self.policy.actor
        optimizer = self.flight_optimizer if self.joint else self.actor_optimizer
        old = batch["flight_log_probs" if self.joint else "log_probs"]
        advantages = batch["flight_advantages" if self.joint else "advantages"]
        total = len(old)
        loss_total = entropy_total = kl_total = clip_total = 0.0
        profile = dict(forward_s=0.0, backward_s=0.0, optimizer_s=0.0)
        memory = process_memory()
        for name in ("forward", "backward", "optimizer"):
            profile[name + "_memory"] = dict(memory)
        optimizer.zero_grad()
        for start, end in batch["flight_chunks"]:
            started = self._start_timer()
            log_probs, entropies = self.policy.evaluate_flight_chunk(batch, start, end)
            log_ratio = log_probs - old[start:end]
            ratios = log_ratio.exp()
            loss = -torch.min(ratios * advantages[start:end], ratios.clamp(
                1 - self.args.clip_param, 1 + self.args.clip_param,
            ) * advantages[start:end]).sum() / total
            entropy = entropies.sum() / total
            profile["forward_s"] += self._stop_timer(started, "forward")
            started = self._start_timer()
            (loss - self.args.entropy_coef * entropy).backward()
            profile["backward_s"] += self._stop_timer(started, "backward")
            loss_total += _scalar(loss)
            entropy_total += _scalar(entropy)
            kl_total += _scalar(((ratios - 1) - log_ratio).sum() / total)
            clip_total += _scalar(((ratios - 1).abs() > self.args.clip_param).float().sum() / total)
            memory = process_memory()
            for stage in ("forward", "backward"):
                for key in memory:
                    profile[stage + "_memory"][key] = max(profile[stage + "_memory"][key], memory[key])
            del log_probs, entropies, log_ratio, ratios, loss, entropy
        started = self._start_timer()
        norm = nn.utils.clip_grad_norm_(actor.parameters(), self.args.max_grad_norm)
        optimizer.step()
        profile["optimizer_s"] = self._stop_timer(started, "optimizer")
        profile["optimizer_memory"] = process_memory()
        return loss_total, entropy_total, kl_total, clip_total, norm, profile

    def ppo_update_full(self, batch):
        """对完整 actor batch 更新策略，并更新一次集中式 critic。"""
        flight_stats = None
        if self.policy.flight_encoder == "hgnn":
            values = None if self.policy.critic_mode == "hgnn" else self.policy.critic(batch["states"])
            policy_loss, entropy, kl, clip, actor_norm, timing = self.update_flight_actor(batch)
            flight_stats = kl, clip
            forward_s, backward_s, optimizer_s = (timing[k + "_s"] for k in ("forward", "backward", "optimizer"))
            forward_memory, backward_memory, optimizer_memory = (timing[k + "_memory"] for k in ("forward", "backward", "optimizer"))
        else:
            forward_started = self._start_timer()
            values, log_probs, entropy = self.policy.evaluate_actions(batch)
            log_ratio = log_probs - batch["log_probs"]
            ratios = torch.exp(log_ratio)
            surr1 = ratios * batch["advantages"]
            surr2 = ratios.clamp(
                1.0 - self.args.clip_param, 1.0 + self.args.clip_param,
            ) * batch["advantages"]
            policy_loss = -torch.min(surr1, surr2).sum(dim=-1, keepdim=True).mean()
            forward_s = self._stop_timer(forward_started, "forward")
            forward_memory = process_memory()

            self.actor_optimizer.zero_grad()
            backward_started = self._start_timer()
            (policy_loss - entropy * self.args.entropy_coef).backward()
            backward_s = self._stop_timer(backward_started, "backward")
            backward_memory = process_memory()

            optimizer_started = self._start_timer()
            actor_norm = nn.utils.clip_grad_norm_(
                self.policy.actor.parameters(), self.args.max_grad_norm,
            )
            self.actor_optimizer.step()
            optimizer_s = self._stop_timer(optimizer_started, "optimizer")
            optimizer_memory = process_memory()

        if "global_graphs" in batch:
            value_loss, critic_norm, critic_profile = self.update_graph_critic(batch)
            forward_s += critic_profile["forward_s"]
            backward_s += critic_profile["backward_s"]
            optimizer_s += critic_profile["optimizer_s"]
            value_forward_memory = critic_profile["forward_memory"]
            critic_backward_memory = critic_profile["backward_memory"]
            critic_optimizer_memory = critic_profile["optimizer_memory"]
        else:
            value_forward_started = self._start_timer()
            value_loss = self.cal_value_loss(values, batch["value_preds"], batch["returns"], update_stats=not batch.get("replay",False))
            forward_s += self._stop_timer(value_forward_started, "forward")
            value_forward_memory = process_memory()

            self.critic_optimizer.zero_grad()
            critic_backward_started = self._start_timer()
            (value_loss * self.args.value_loss_coef).backward()
            backward_s += self._stop_timer(critic_backward_started, "backward")
            critic_backward_memory = process_memory()

            critic_optimizer_started = self._start_timer()
            critic_norm = nn.utils.clip_grad_norm_(
                self.policy.critic.parameters(), self.args.max_grad_norm,
            )
            self.critic_optimizer.step()
            optimizer_s += self._stop_timer(critic_optimizer_started, "optimizer")
            critic_optimizer_memory = process_memory()

        losses = dict(
            value_loss=_scalar(value_loss),
            policy_loss=_scalar(policy_loss),
            entropy=_scalar(entropy),
            approx_kl=flight_stats[0] if flight_stats is not None else _scalar(((ratios - 1) - log_ratio).mean()),
            clip_fraction=flight_stats[1] if flight_stats is not None else _scalar(((ratios - 1).abs() > self.args.clip_param).float().mean()),
            actor_grad_norm=_scalar(actor_norm),
            critic_grad_norm=_scalar(critic_norm),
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
        chunks = batch.get("placement_chunks", [
            (None, None, start, min(start + self.placement_chunk_size, total_tasks))
            for start in range(0, total_tasks, self.placement_chunk_size)
        ])
        for graph_start, graph_end, start, end in chunks:
            forward_started = self._start_timer()
            log_probs, entropies = self.policy.evaluate_placement_chunk(
                batch, start, end, graph_start, graph_end,
            )
            log_ratio = log_probs - batch["log_probs"][start:end]
            ratios = torch.exp(log_ratio)
            advantages = batch["advantages"][start:end]
            surr1 = ratios * advantages
            surr2 = ratios.clamp(
                1.0 - self.args.clip_param, 1.0 + self.args.clip_param,
            ) * advantages
            policy_loss = -torch.min(surr1, surr2).sum() / total_tasks
            entropy = entropies.sum() / total_tasks
            forward_s += self._stop_timer(forward_started, "forward")
            memory = process_memory()
            forward_rss_mb = max(forward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            backward_started = self._start_timer()
            (policy_loss - entropy * self.args.entropy_coef).backward()
            backward_s += self._stop_timer(backward_started, "backward")
            memory = process_memory()
            backward_rss_mb = max(backward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            policy_loss_total += _scalar(policy_loss)
            entropy_total += _scalar(entropy)
            approx_kl_total += _scalar(((ratios - 1) - log_ratio).sum() / total_tasks)
            clip_fraction_total += _scalar(((ratios - 1).abs() > self.args.clip_param).float().sum() / total_tasks)
            del log_probs, entropies, log_ratio, ratios, advantages
            del surr1, surr2, policy_loss, entropy

        optimizer_started = self._start_timer()
        actor_norm = nn.utils.clip_grad_norm_(
            self.policy.actor.parameters(), self.args.max_grad_norm,
        )
        self.actor_optimizer.step()
        optimizer_s += self._stop_timer(optimizer_started, "optimizer")
        memory = process_memory()
        optimizer_rss_mb = max(optimizer_rss_mb, memory["rss_mb"])
        peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        if "global_graphs" in batch:
            value_loss, critic_norm, critic_profile = self.update_graph_critic(batch)
            forward_s += critic_profile["forward_s"]
            backward_s += critic_profile["backward_s"]
            optimizer_s += critic_profile["optimizer_s"]
            forward_rss_mb = max(forward_rss_mb, critic_profile["forward_memory"]["rss_mb"])
            backward_rss_mb = max(backward_rss_mb, critic_profile["backward_memory"]["rss_mb"])
            optimizer_rss_mb = max(optimizer_rss_mb, critic_profile["optimizer_memory"]["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, *(critic_profile[stage + "_memory"]["peak_rss_mb"]
                                           for stage in ("forward", "backward", "optimizer")))
        else:
            value_forward_started = self._start_timer()
            values = self.policy.critic(batch["states"])
            value_loss = self.cal_value_loss(values, batch["value_preds"], batch["returns"], update_stats=not batch.get("replay",False))
            forward_s += self._stop_timer(value_forward_started, "forward")
            memory = process_memory()
            forward_rss_mb = max(forward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            self.critic_optimizer.zero_grad()
            backward_started = self._start_timer()
            (value_loss * self.args.value_loss_coef).backward()
            backward_s += self._stop_timer(backward_started, "backward")
            memory = process_memory()
            backward_rss_mb = max(backward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            optimizer_started = self._start_timer()
            critic_norm = nn.utils.clip_grad_norm_(
                self.policy.critic.parameters(), self.args.max_grad_norm,
            )
            self.critic_optimizer.step()
            optimizer_s += self._stop_timer(optimizer_started, "optimizer")
            memory = process_memory()
            optimizer_rss_mb = max(optimizer_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        losses = dict(
            value_loss=_scalar(value_loss),
            policy_loss=policy_loss_total,
            entropy=entropy_total,
            approx_kl=approx_kl_total,
            clip_fraction=clip_fraction_total,
            actor_grad_norm=_scalar(actor_norm),
            critic_grad_norm=_scalar(critic_norm),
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
        if self.shared:
            raise ValueError("共享双头使用 train_replay")
        forward_s = backward_s = optimizer_s = 0.0
        initial_memory = process_memory()
        forward_rss_mb = backward_rss_mb = optimizer_rss_mb = initial_memory["rss_mb"]
        peak_rss_mb = initial_memory["peak_rss_mb"]

        flight_stats = None
        if self.policy.flight_encoder == "hgnn":
            values = None if self.policy.critic_mode == "hgnn" else self.policy.critic(batch["states"])
            flight_policy_loss, flight_entropy, kl, clip, flight_norm, timing = self.update_flight_actor(batch)
            flight_stats = kl, clip
            forward_s, backward_s, optimizer_s = (timing[k + "_s"] for k in ("forward", "backward", "optimizer"))
            forward_rss_mb, backward_rss_mb, optimizer_rss_mb = (timing[k + "_memory"]["rss_mb"] for k in ("forward", "backward", "optimizer"))
            peak_rss_mb = max(timing[k + "_memory"]["peak_rss_mb"] for k in ("forward", "backward", "optimizer"))
        else:
            # 飞行 actor 使用完整 UAV batch 更新。
            forward_started = self._start_timer()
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
            forward_s += self._stop_timer(forward_started, "forward")
            memory = process_memory()
            forward_rss_mb = max(forward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            self.flight_optimizer.zero_grad()
            backward_started = self._start_timer()
            (flight_policy_loss - flight_entropy * self.args.entropy_coef).backward()
            backward_s += self._stop_timer(backward_started, "backward")
            memory = process_memory()
            backward_rss_mb = max(backward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            optimizer_started = self._start_timer()
            flight_norm = nn.utils.clip_grad_norm_(
                self.policy.flight_actor.parameters(), self.args.max_grad_norm,
            )
            self.flight_optimizer.step()
            optimizer_s += self._stop_timer(optimizer_started, "optimizer")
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
        chunks = batch.get("placement_chunks", [
            (None, None, start, min(start + self.placement_chunk_size, total_tasks))
            for start in range(0, total_tasks, self.placement_chunk_size)
        ])
        for graph_start, graph_end, start, end in chunks:
            forward_started = self._start_timer()
            log_probs, entropies = self.policy.evaluate_placement_chunk(
                batch, start, end, graph_start, graph_end,
            )
            log_ratio = log_probs - batch["placement_log_probs"][start:end]
            ratios = torch.exp(log_ratio)
            advantages = batch["placement_advantages"][start:end]
            surr1 = ratios * advantages
            surr2 = ratios.clamp(
                1.0 - self.args.clip_param, 1.0 + self.args.clip_param,
            ) * advantages
            chunk_policy_loss = -torch.min(surr1, surr2).sum() / total_tasks
            chunk_entropy = entropies.sum() / total_tasks
            forward_s += self._stop_timer(forward_started, "forward")
            memory = process_memory()
            forward_rss_mb = max(forward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            backward_started = self._start_timer()
            (chunk_policy_loss - chunk_entropy * self.args.entropy_coef).backward()
            backward_s += self._stop_timer(backward_started, "backward")
            memory = process_memory()
            backward_rss_mb = max(backward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            placement_policy_loss += _scalar(chunk_policy_loss)
            placement_entropy += _scalar(chunk_entropy)
            placement_approx_kl += (
                _scalar(((ratios - 1) - log_ratio).sum() / total_tasks)
            )
            placement_clip_fraction += _scalar(((ratios - 1).abs() > self.args.clip_param).float().sum() / total_tasks)
            del log_probs, entropies, log_ratio, ratios, advantages
            del surr1, surr2, chunk_policy_loss, chunk_entropy

        if total_tasks > 0:
            optimizer_started = self._start_timer()
            placement_norm = _scalar(nn.utils.clip_grad_norm_(
                self.policy.placement_actor.parameters(), self.args.max_grad_norm,
            ))
            self.placement_optimizer.step()
            optimizer_s += self._stop_timer(optimizer_started, "optimizer")
            memory = process_memory()
            optimizer_rss_mb = max(optimizer_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        # 两个 actor 更新完成后，团队价值只计算、反向传播和更新一次。
        if "global_graphs" in batch:
            value_loss, critic_norm, critic_profile = self.update_graph_critic(batch)
            forward_s += critic_profile["forward_s"]
            backward_s += critic_profile["backward_s"]
            optimizer_s += critic_profile["optimizer_s"]
            forward_rss_mb = max(forward_rss_mb, critic_profile["forward_memory"]["rss_mb"])
            backward_rss_mb = max(backward_rss_mb, critic_profile["backward_memory"]["rss_mb"])
            optimizer_rss_mb = max(optimizer_rss_mb, critic_profile["optimizer_memory"]["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, *(critic_profile[stage + "_memory"]["peak_rss_mb"]
                                           for stage in ("forward", "backward", "optimizer")))
        else:
            value_forward_started = self._start_timer()
            value_loss = self.cal_value_loss(values, batch["value_preds"], batch["returns"],
                                                 update_stats=not batch.get("replay", False))
            forward_s += self._stop_timer(value_forward_started, "forward")
            memory = process_memory()
            forward_rss_mb = max(forward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            self.critic_optimizer.zero_grad()
            backward_started = self._start_timer()
            (value_loss * self.args.value_loss_coef).backward()
            backward_s += self._stop_timer(backward_started, "backward")
            memory = process_memory()
            backward_rss_mb = max(backward_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

            optimizer_started = self._start_timer()
            critic_norm = nn.utils.clip_grad_norm_(
                self.policy.critic.parameters(), self.args.max_grad_norm,
            )
            self.critic_optimizer.step()
            optimizer_s += self._stop_timer(optimizer_started, "optimizer")
            memory = process_memory()
            optimizer_rss_mb = max(optimizer_rss_mb, memory["rss_mb"])
            peak_rss_mb = max(peak_rss_mb, memory["peak_rss_mb"])

        losses = dict(
            value_loss=_scalar(value_loss),
            flight_policy_loss=_scalar(flight_policy_loss),
            flight_entropy=_scalar(flight_entropy),
            flight_approx_kl=flight_stats[0] if flight_stats is not None else _scalar(((flight_ratios - 1) - flight_log_ratio).mean()),
            flight_clip_fraction=flight_stats[1] if flight_stats is not None else _scalar((
                (flight_ratios - 1).abs() > self.args.clip_param
            ).float().mean()),
            flight_grad_norm=_scalar(flight_norm),
            placement_policy_loss=placement_policy_loss,
            placement_entropy=placement_entropy,
            placement_approx_kl=placement_approx_kl,
            placement_clip_fraction=placement_clip_fraction,
            placement_grad_norm=placement_norm,
            placement_update_skipped=float(total_tasks == 0),
            critic_grad_norm=_scalar(critic_norm),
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

    def backward_heads(self, batch):
        """按整批权重累加两头梯度，记录合并裁剪前各头对共享层的贡献。"""
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor = self.policy.actor
        shared = tuple(actor.base.parameters())
        counts = dict(flight=len(batch["flight"]), placement=len(batch["owners"]))
        stats = {key: batch["values"].new_zeros(4) for key in counts}
        for head, part, logs, entropy in self.policy.evaluate_heads(batch, self.placement_chunk_size):
            flight = head == "flight"
            weights = 1 / counts[head] if flight else batch["placement_weights"][part]
            parts = action_terms(logs, batch[head + "_log_probs"][part],
                                 batch[head + "_advantages"][part], entropy, weights, self.args.clip_param)
            last = not counts["placement"] or (not flight and part.stop >= counts["placement"])
            (0.5 * (parts[0] - self.args.entropy_coef * parts[1])).backward(retain_graph=not last)
            with torch.no_grad():
                stats[head][:3] += parts[:3]
                stats[head][3] = torch.maximum(stats[head][3], parts[3])
            if flight and shared:
                flight_grads = torch.cat([p.grad.flatten() for p in shared])
        report = {}
        for head, values in stats.items():
            report[head + "_count"] = counts[head]
            for name, value in zip(("loss", "entropy", "clip", "ratio_error"), values.tolist()):
                report[head + "_" + name] = value
        if shared:
            combined = torch.cat([p.grad.flatten() for p in shared])
            report.update(flight_shared_norm=flight_grads.norm().item(),
                          placement_shared_norm=(combined - flight_grads).norm().item())
        return report

    def update_heads(self, batch):
        """整批联合裁剪一次 Actor 梯度，Critic 按环境步独立更新一次。"""
        report = self.backward_heads(batch)
        actor_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.args.max_grad_norm)
        self.actor_optimizer.step()
        self.critic_optimizer.zero_grad(set_to_none=True)
        values = self.policy.evaluate_values(batch)
        loss = self.cal_value_loss(values, batch["value_preds"], batch["returns"], update_stats=False)
        (self.args.value_loss_coef * loss).backward()
        critic_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.args.max_grad_norm)
        self.critic_optimizer.step()
        return dict(**report, value_loss=loss.item(), value_count=len(values),
                    actor_norm=actor_norm.item(), critic_norm=critic_norm.item())

    def segment_advantages(self, batch, values, following):
        """各段独立逆推优势，段末只用真实下一状态，局末不自举。"""
        length = self.args.sequence_length
        alive = 1 - batch["dones"]
        delta = (batch["rewards"] + self.args.gamma * alive * following - values).view(-1, length)
        continuation = alive.view_as(delta)
        gae = torch.zeros_like(delta[:, 0])
        advantages = torch.empty_like(delta)
        for t in reversed(range(length)):
            gae = delta[:, t] + self.args.gamma * self.args.gae_lambda * continuation[:, t] * gae
            advantages[:, t] = gae
        return advantages.reshape(-1, 1)

    def train_replay(self, batch):
        """逐段重算 GAE，段末非终止时自举，归一化统计只更新一次。"""
        started = perf_counter()
        next_graphs = batch.pop("next_global_graphs", None)
        if next_graphs is not None:
            batch["next_critic_chunks"] = [self.policy.critic.prepare_graph(next_graphs[i:i+self.critic_chunk_size])
                                           for i in range(0,len(next_graphs),self.critic_chunk_size)]
        self.policy.prepare_batch(batch, self.critic_chunk_size)
        if self.device.type == "cuda":
            batch = _move_batch(batch, self.device)
        if self.device.type == "cuda": torch.cuda.synchronize(self.device)
        self.replay_transfer_s = perf_counter() - started
        with torch.no_grad():
            def value_at(next_state=False):
                if self.policy.critic_mode == "hgnn":
                    if not next_state:
                        return torch.cat([self.policy.evaluate_values(batch,i,min(i+self.critic_chunk_size,len(batch["returns"])))
                                          for i in range(0,len(batch["returns"]),self.critic_chunk_size)])
                    return torch.cat([self.policy.critic.forward_graph(graph,batch["next_global_stats"][j*self.critic_chunk_size:(j+1)*self.critic_chunk_size])
                                      for j,graph in enumerate(batch["next_critic_chunks"])])
                return self.policy.critic(batch["next_states" if next_state else "states"])
            mean, variance = self.value_normalizer.running_mean_var()
            current, following = value_at(), value_at(True)
            values = current * variance.sqrt() + mean
            length = self.args.sequence_length
            next_values = following * variance.sqrt() + mean
            advantages = self.segment_advantages(batch, values, next_values)
            targets = advantages+values
            self.replay_targets, self.replay_values = targets.detach(), values.detach()
            advantages = (advantages-advantages.mean())/(advantages.std(unbiased=False)+1e-5)
            self.value_normalizer.update(targets)
            batch.update(returns=targets, value_preds=current)
            agents = batch["observations"].shape[0] // len(targets)
            if self.shared:
                flight_adv = advantages.repeat_interleave(agents, dim=0)
                batch.update(values=current, old_values=values, advantages=advantages,
                             bootstrap=(next_values*(1-batch["dones"])).view(-1,length)[:, -1],
                             flight_advantages=flight_adv, placement_advantages=flight_adv[batch["owners"]],
                             placement_weights=placement_weights(batch["owners"], self.args.placement_average))
            elif self.joint:
                batch["flight_advantages"] = advantages.repeat_interleave(agents,dim=0)
                batch["placement_advantages"] = advantages.repeat_interleave(batch["task_counts"],dim=0)
            else:
                counts = agents if self.policy.flight == "actor" else batch["task_counts"]
                batch["advantages"] = advantages.repeat_interleave(counts,dim=0)
        if self.shared:
            return [self.update_heads(batch) for _ in range(self.args.ppo_epoch)]
        batch["replay"] = True
        totals = {}
        for _ in range(self.args.ppo_epoch):
            losses, _ = self.ppo_update(batch)
            for key,value in losses.items(): totals[key] = totals.get(key,0.0)+float(value)
            self._events.clear()
        return {key:value/self.args.ppo_epoch for key,value in totals.items()}

    def train(self, buffer, rng):
        """归一化团队优势、释放原始缓存，再执行多轮 PPO minibatch 更新。"""
        if self.shared:
            raise ValueError("共享双头使用 online 的回放批次")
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
        if self.device.type == "cuda" or self.policy.flight_encoder == "hgnn":
            for batch in batches:
                self.policy.prepare_batch(batch, self.critic_chunk_size)
        profile_totals["packing_s"] = perf_counter() - packing_started
        packing_memory = process_memory()
        profile_maxima["packing_rss_mb"] = max(
            profile_maxima["packing_rss_mb"], packing_memory["rss_mb"],
        )
        profile_peak_rss_mb = max(profile_peak_rss_mb, packing_memory["peak_rss_mb"])
        buffer.release_training_storage()
        del advantages
        post_release_memory = process_memory()

        gpu_profile = {}
        if self.device.type == "cuda":
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            torch.cuda.set_device(index)
            torch.cuda.reset_peak_memory_stats(self.device)
            transferring = perf_counter()
            self._move_models(self.device)
            batches = tuple(_move_batch(batch, self.device) for batch in batches)
            torch.cuda.synchronize(self.device)
            gpu_profile["h2d_s"] = perf_counter() - transferring
            self._gpu_active = True
            self._events.clear()
            computing = perf_counter()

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

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            gpu_profile["gpu_compute_s"] = perf_counter() - computing
            for stage in ("forward", "backward", "optimizer"):
                profile_totals[stage + "_s"] = sum(
                    first.elapsed_time(last) / 1000.0
                    for name, first, last in self._events if name == stage
                )
            gpu_profile["gpu_peak_allocated_mb"] = torch.cuda.max_memory_allocated(self.device) / 2**20
            gpu_profile["gpu_peak_reserved_mb"] = torch.cuda.max_memory_reserved(self.device) / 2**20
            transferring = perf_counter()
            self._move_models(torch.device("cpu"))
            totals = {name: float(value) for name, value in totals.items()}
            gpu_profile["d2h_s"] = perf_counter() - transferring
            self._gpu_active = False
            self._events.clear()

        training_end_memory = process_memory()
        divisor = self.args.ppo_epoch * self.args.num_mini_batch
        return (
            {key: value / divisor for key, value in totals.items()}
            | profile_totals
            | profile_maxima
            | gpu_profile
            | {
                "training_start_rss_mb": training_start_memory["rss_mb"],
                "post_release_rss_mb": post_release_memory["rss_mb"],
                "training_end_rss_mb": training_end_memory["rss_mb"],
                "training_peak_rss_mb": max(
                    profile_peak_rss_mb, training_end_memory["peak_rss_mb"],
                ),
            }
        )

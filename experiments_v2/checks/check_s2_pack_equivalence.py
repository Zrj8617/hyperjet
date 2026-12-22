"""用同一批真实 S2 样本比较逐 epoch 打包与单次打包复用。"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from environment_v2.settings import load_settings
from environment_v2.simulator import Simulator
from experiments_v2.runs.train import collect_episode, initialize_worker
from methods_v2.ers import ERS
from methods_v2.learning.mappo import MAPPO
from methods_v2.mappo.buffer import PlacementRolloutBuffer
from methods_v2.mappo.features import FeatureBuilder
from methods_v2.mappo.policy import Policy, checkpoint_args


LOSS_NAMES = (
    "value_loss", "policy_loss", "entropy", "approx_kl", "clip_fraction",
    "actor_grad_norm", "critic_grad_norm",
)


def make_trainer(settings, args, checkpoint):
    """从完全相同的 checkpoint 状态建立策略、优化器和 ValueNorm。"""
    builder = FeatureBuilder(settings, ERS(Simulator(settings).router, settings), args.user_info)
    policy = Policy(builder, args)
    trainer = MAPPO(policy, args)
    policy.actor.load_state_dict(checkpoint["actor"])
    policy.critic.load_state_dict(checkpoint["critic"])
    trainer.actor_optimizer.load_state_dict(deepcopy(checkpoint["actor_optimizer"]))
    trainer.critic_optimizer.load_state_dict(deepcopy(checkpoint["critic_optimizer"]))
    trainer.value_normalizer.load_state_dict(deepcopy(checkpoint["value_normalizer"]))
    return trainer


def make_buffer(args, results):
    """让两条训练路径引用同一批只读采样数组。"""
    buffer = PlacementRolloutBuffer(args)
    for result in results:
        buffer.add_episode(result["samples"], result["rewards"], result["values"])
    return buffer


def legacy_train(trainer, buffer, rng):
    """保留修改前每个 PPO epoch 重新拼接 batch 的训练顺序。"""
    trainer.policy.actor.train()
    trainer.policy.critic.train()
    buffer.compute_returns(trainer.value_normalizer)
    advantages = buffer.returns - trainer.value_normalizer.denormalize(buffer.value_preds)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)
    totals = {}
    for _ in range(trainer.args.ppo_epoch):
        for batch in buffer.feed_forward_generator(advantages, rng):
            losses, _ = trainer.ppo_update_full(batch)
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + value
    divisor = trainer.args.ppo_epoch * trainer.args.num_mini_batch
    return {key: value / divisor for key, value in totals.items()}


def module_max_abs(left, right):
    """返回两个模块对应参数的最大绝对差。"""
    return max(
        (left.state_dict()[name] - value).abs().max().item()
        for name, value in right.state_dict().items()
    )


def valuenorm_max_abs(left, right):
    """返回两个 ValueNorm 状态的最大绝对差。"""
    return max(
        (left.state_dict()[name] - value).abs().max().item()
        for name, value in right.state_dict().items()
    )


def optimizer_steps(optimizer):
    """列出 Adam 中所有已初始化参数的 step。"""
    return sorted({int(state["step"].item()) for state in optimizer.state.values() if "step" in state})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--placement-chunk-size", type=int, default=8192)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()

    checkpoint = torch.load(options.checkpoint, map_location="cpu", weights_only=False)
    args = checkpoint_args(checkpoint["args"])
    args.placement_chunk_size = options.placement_chunk_size
    torch.set_num_threads(args.training_threads)
    settings = load_settings(PROJECT_ROOT / "config")
    initialize_worker(settings, args)
    actor = {name: value.numpy().copy() for name, value in checkpoint["actor"].items()}
    critic = {name: value.numpy().copy() for name, value in checkpoint["critic"].items()}
    results = [
        collect_episode((args.train_seed, checkpoint["next_episode"] + index, actor, critic, False))
        for index in range(options.episodes)
    ]
    task_count = sum(len(sample["owners"]) for result in results for sample in result["samples"])

    legacy = make_trainer(settings, args, checkpoint)
    full_args = deepcopy(args)
    full_args.placement_chunk_size = task_count + 1
    packed_full = make_trainer(settings, full_args, checkpoint)
    chunked = make_trainer(settings, args, checkpoint)
    legacy_rng = np.random.default_rng()
    packed_full_rng = np.random.default_rng()
    chunked_rng = np.random.default_rng()
    legacy_rng.bit_generator.state = deepcopy(checkpoint["numpy_rng"])
    packed_full_rng.bit_generator.state = deepcopy(checkpoint["numpy_rng"])
    chunked_rng.bit_generator.state = deepcopy(checkpoint["numpy_rng"])

    legacy_losses = legacy_train(legacy, make_buffer(args, results), legacy_rng)
    packed_full_losses = packed_full.train(make_buffer(full_args, results), packed_full_rng)
    chunked_losses = chunked.train(make_buffer(args, results), chunked_rng)
    report = {
        "episodes": options.episodes,
        "task_count": task_count,
        "ppo_epoch": args.ppo_epoch,
        "num_mini_batch": args.num_mini_batch,
        "placement_chunk_size": args.placement_chunk_size,
        "legacy_losses": {name: legacy_losses[name] for name in LOSS_NAMES},
        "packed_full_losses": {name: packed_full_losses[name] for name in LOSS_NAMES},
        "chunked_losses": {name: chunked_losses[name] for name in LOSS_NAMES},
        "legacy_to_packed_full_loss_abs_diff": {
            name: abs(legacy_losses[name] - packed_full_losses[name]) for name in LOSS_NAMES
        },
        "packed_full_to_chunked_loss_abs_diff": {
            name: abs(packed_full_losses[name] - chunked_losses[name]) for name in LOSS_NAMES
        },
        "legacy_to_packed_full_actor_parameter_max_abs_diff": module_max_abs(
            legacy.policy.actor, packed_full.policy.actor,
        ),
        "packed_full_to_chunked_actor_parameter_max_abs_diff": module_max_abs(
            packed_full.policy.actor, chunked.policy.actor,
        ),
        "legacy_to_chunked_critic_parameter_max_abs_diff": module_max_abs(
            legacy.policy.critic, chunked.policy.critic,
        ),
        "legacy_to_chunked_valuenorm_max_abs_diff": valuenorm_max_abs(
            legacy.value_normalizer, chunked.value_normalizer,
        ),
        "legacy_actor_optimizer_steps": optimizer_steps(legacy.actor_optimizer),
        "packed_full_actor_optimizer_steps": optimizer_steps(packed_full.actor_optimizer),
        "chunked_actor_optimizer_steps": optimizer_steps(chunked.actor_optimizer),
        "legacy_critic_optimizer_steps": optimizer_steps(legacy.critic_optimizer),
        "packed_full_critic_optimizer_steps": optimizer_steps(packed_full.critic_optimizer),
        "chunked_critic_optimizer_steps": optimizer_steps(chunked.critic_optimizer),
        "rng_state_equal": (
            legacy_rng.bit_generator.state == packed_full_rng.bit_generator.state
            == chunked_rng.bit_generator.state
        ),
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

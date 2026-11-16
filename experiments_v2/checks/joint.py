"""检查双 actor 联合采样、缓存、更新与续训。"""

import argparse
import subprocess
import copy
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tomllib
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from environment_v2.settings import load_settings
from environment_v2.simulator import Simulator
from experiments_v2.runs.train import (
    copy_config,
    collect_episode,
    initialize_worker,
    numpy_state,
    train as run_training,
)
from experiments_v2.checks.replay import load_policy, run_case, checkpoint_label
from experiments_v2.runs.plot import load_seed_rows, save_health
from methods_v2.ers import ERS
from methods_v2.learning.mappo import MAPPO
from methods_v2.mappo.buffer import JointRolloutBuffer
from methods_v2.mappo.features import FeatureBuilder
from methods_v2.mappo.policy import Policy, checkpoint_args


CHECK_ROOT = PROJECT_ROOT / "output/checks/joint"
SMOKE_ROOT = PROJECT_ROOT / "output/checks/smoke/joint"


class OrderedRng:
    """按原顺序返回样本索引，便于检查展开结果。"""

    def permutation(self, size):
        return np.arange(size)


def make_sample(owners):
    """创建指定任务数的联合时隙样本。"""
    owners = np.asarray(owners, dtype=np.int64)
    task_count = len(owners)
    return {
        "observations": np.zeros((5, 32), dtype=np.float32),
        "state": np.zeros(180, dtype=np.float32),
        "flight": np.zeros((5, 2), dtype=np.float32),
        "flight_log_probs": np.zeros((5, 1), dtype=np.float32),
        "task_features": np.zeros((task_count, 6, 16), dtype=np.float32),
        "available_actions": np.ones((task_count, 6), dtype=np.bool_),
        "owners": owners,
        "placements": np.zeros((task_count, 1), dtype=np.int64),
        "placement_log_probs": np.zeros((task_count, 1), dtype=np.float32),
    }


def check_buffer_layout():
    """检查 owners 偏移、两类优势展开和团队价值行数。"""
    samples = [
        make_sample([0, 4]),
        make_sample([]),
        make_sample([1, 1, 3]),
    ]
    buffer = SimpleNamespace(
        samples=samples,
        args=SimpleNamespace(num_mini_batch=1),
        value_preds=np.zeros((3, 1), dtype=np.float32),
        returns=np.zeros((3, 1), dtype=np.float32),
    )
    advantages = np.asarray([[1], [2], [3]], dtype=np.float32)
    batch = next(JointRolloutBuffer.feed_forward_generator(
        buffer, advantages, OrderedRng(),
    ))

    expected_owners = np.asarray([0, 4, 11, 11, 13])
    expected_flight = np.asarray([1] * 5 + [2] * 5 + [3] * 5)
    expected_placement = np.asarray([1, 1, 3, 3, 3])

    np.testing.assert_array_equal(batch["owners"].numpy(), expected_owners)
    np.testing.assert_array_equal(
        batch["flight_advantages"].numpy().ravel(), expected_flight,
    )
    np.testing.assert_array_equal(
        batch["placement_advantages"].numpy().ravel(), expected_placement,
    )
    assert batch["states"].shape == (3, 180)
    assert batch["value_preds"].shape == (3, 1)
    assert batch["returns"].shape == (3, 1)
    assert batch["observations"].shape == (15, 32)
    assert batch["flight"].shape == (15, 2)
    assert batch["placements"].shape == (5, 1)

    return {
        "owners": batch["owners"].tolist(),
        "flight_advantages": batch["flight_advantages"].ravel().tolist(),
        "placement_advantages": batch["placement_advantages"].ravel().tolist(),
        "states_shape": list(batch["states"].shape),
        "value_preds_shape": list(batch["value_preds"].shape),
        "returns_shape": list(batch["returns"].shape),
        "observations_shape": list(batch["observations"].shape),
        "flight_shape": list(batch["flight"].shape),
        "placements_shape": list(batch["placements"].shape),
    }


def load_joint_args():
    """读取现有 MAPPO 配置并应用联合检查设置。"""
    path = PROJECT_ROOT / "config/methods/mappo.toml"
    with path.open("rb") as stream:
        args = SimpleNamespace(**tomllib.load(stream))
    args.flight = "actor"
    args.placement = "actor"
    args.flight_actor = "shared"
    args.user_info = "full"
    args.gamma = 0.99
    args.train_seed = 10
    args.evaluation_seed = 1
    args.episodes_per_update = 2
    args.rollout_workers = 2
    args.evaluation_interval = 1
    args.evaluation_episodes = 10
    args.placement_chunk_size = getattr(args, "placement_chunk_size", 65536)
    return args


def build_policy(settings, args):
    """按当前联合配置创建特征构造器和策略。"""
    simulator = Simulator(settings)
    builder = FeatureBuilder(
        settings, ERS(simulator.router, settings), args.user_info,
    )
    policy = Policy(builder, args)
    return simulator, builder, policy


def collect_probe_samples(settings, args, policy, simulator, builder):
    """从一个实际回合收集用于概率和梯度检查的时隙样本。"""
    policy.flight_actor.eval()
    policy.placement_actor.eval()
    policy.critic.eval()
    generator = torch.Generator().manual_seed(20261115)
    snapshot = simulator.reset(args.train_seed, 0)
    samples, values = [], []
    task_count = 0

    while snapshot is not None and len(samples) < 12:
        features = builder.build(snapshot)
        action, sample, value = policy.act(
            features, generator, deterministic=False,
        )
        flight, placements = action
        samples.append(sample)
        values.append(value)
        task_count += len(sample["owners"])
        _, snapshot = simulator.step(flight, placements)
        if len(samples) >= 3 and task_count >= 5:
            break

    if len(samples) < 2 or task_count == 0:
        raise RuntimeError("实际探测回合未收集到足够的时隙或放置任务。")
    return samples, np.asarray(values, dtype=np.float32).reshape(-1, 1)


def make_training_batch(samples, values, args):
    """用联合 Buffer 的真实组装逻辑生成一个检查 minibatch。"""
    sample_count = len(samples)
    returns = values + np.linspace(
        -0.5, 0.5, sample_count, dtype=np.float32,
    ).reshape(-1, 1)
    raw_advantages = np.linspace(
        -1.0, 1.0, sample_count, dtype=np.float32,
    ).reshape(-1, 1)
    advantages = (
        raw_advantages - raw_advantages.mean()
    ) / (raw_advantages.std() + 1e-5)
    buffer = SimpleNamespace(
        samples=samples,
        args=SimpleNamespace(num_mini_batch=1),
        value_preds=values,
        returns=returns,
    )
    batch = next(JointRolloutBuffer.feed_forward_generator(
        buffer, advantages, OrderedRng(),
    ))
    return batch


def parameter_change(before, module):
    """计算更新前后网络参数的整体变化范数。"""
    total = 0.0
    for name, parameter in module.named_parameters():
        difference = parameter.detach() - before[name]
        total += float(torch.sum(difference * difference))
    return total ** 0.5


def check_probabilities_and_update(policy, args, batch):
    """检查新旧动作概率，并统计一个 minibatch 的实际更新次数。"""
    task_count = int(batch["placements"].shape[0])
    with torch.no_grad():
        _, flight_log_probs, _ = policy.evaluate_actions(batch)
        flight_log_prob_error = float(
            (flight_log_probs - batch["flight_log_probs"]).abs().max()
        )
        flight_ratio_error = float(
            (torch.exp(flight_log_probs - batch["flight_log_probs"]) - 1).abs().max()
        )

        if task_count:
            placement_log_probs, _ = policy.evaluate_placement_chunk(
                batch, 0, task_count,
            )
            placement_log_prob_error = float(
                (placement_log_probs - batch["placement_log_probs"]).abs().max()
            )
            placement_ratio_error = float(
                (
                    torch.exp(
                        placement_log_probs - batch["placement_log_probs"]
                    ) - 1
                ).abs().max()
            )
        else:
            placement_log_prob_error = None
            placement_ratio_error = None

    flight_parameter_ids = {
        id(parameter) for parameter in policy.flight_actor.parameters()
    }
    placement_parameter_ids = {
        id(parameter) for parameter in policy.placement_actor.parameters()
    }
    assert flight_parameter_ids.isdisjoint(placement_parameter_ids)

    trainer = MAPPO(policy, args)
    before_flight = {
        name: parameter.detach().clone()
        for name, parameter in policy.flight_actor.named_parameters()
    }
    before_placement = {
        name: parameter.detach().clone()
        for name, parameter in policy.placement_actor.named_parameters()
    }
    before_critic = {
        name: parameter.detach().clone()
        for name, parameter in policy.critic.named_parameters()
    }

    counts = {"flight_step": 0, "placement_step": 0, "critic_step": 0, "valuenorm_update": 0}

    step_changes = []
    modules = {"flight": policy.flight_actor, "placement": policy.placement_actor, "critic": policy.critic}

    def counted_step(optimizer, key):
        original = optimizer.step

        def step(*values, **kwargs):
            counts[key] += 1
            snapshots = {
                name: {key: value.detach().clone() for key, value in module.named_parameters()}
                for name, module in modules.items()
            }
            result = original(*values, **kwargs)
            differences = {name: parameter_change(snapshots[name], module)
                           for name, module in modules.items()}
            target = key.removesuffix("_step")
            assert differences[target] > 0, (key, differences)
            assert all(value == 0 for name, value in differences.items() if name != target), (key, differences)
            step_changes.append({"step": key, "parameter_changes": differences})
            return result

        optimizer.step = step

    counted_step(trainer.flight_optimizer, "flight_step")
    counted_step(trainer.placement_optimizer, "placement_step")
    counted_step(trainer.critic_optimizer, "critic_step")

    original_update = trainer.value_normalizer.update

    def update(values):
        counts["valuenorm_update"] += 1
        return original_update(values)

    trainer.value_normalizer.update = update
    losses, profile = trainer.ppo_update(batch)

    changes = {
        "flight": parameter_change(before_flight, policy.flight_actor),
        "placement": parameter_change(before_placement, policy.placement_actor),
        "critic": parameter_change(before_critic, policy.critic),
    }
    assert counts["flight_step"] == 1
    assert counts["placement_step"] == (1 if task_count else 0)
    assert counts["critic_step"] == 1
    assert counts["valuenorm_update"] == 1
    assert changes["flight"] > 0
    assert changes["critic"] > 0
    if task_count:
        assert changes["placement"] > 0

    return {
        "task_count": task_count,
        "flight_log_prob_max_abs_error": flight_log_prob_error,
        "flight_ratio_max_abs_error": flight_ratio_error,
        "placement_log_prob_max_abs_error": placement_log_prob_error,
        "placement_ratio_max_abs_error": placement_ratio_error,
        "parameter_change_norm": changes,
        "call_counts": counts,
        "step_parameter_changes": step_changes,
        "losses": losses,
        "profile": profile,
        "actor_parameter_sets_disjoint": True,
    }


def emit_to_files(seed_output, append=False):
    """创建 JSONL 日志写入器。"""
    seed_output.mkdir(parents=True, exist_ok=True)
    log_path = seed_output / "metrics.jsonl"
    mode = "a" if append else "w"
    stream = log_path.open(mode, encoding="utf-8")

    def emit(row):
        line = json.dumps(row, ensure_ascii=False)
        print(line, flush=True)
        stream.write(line + "\n")
        stream.flush()

    return emit, stream


def run_training_case(settings, args, output, updates, checkpoint=None, append=False):
    """调用现有训练函数运行检查批次。"""
    seed_output = output / f"seed{args.train_seed}"
    (seed_output / "checkpoints").mkdir(parents=True, exist_ok=True)
    copy_config(PROJECT_ROOT / "config", PROJECT_ROOT / "config/methods/mappo.toml", output, args)
    emit, stream = emit_to_files(seed_output, append)
    try:
        emit(dict(kind="configuration", method=vars(args), output=str(output),
                  updates=updates, resumed=checkpoint is not None))
        run_training(settings, args, updates, seed_output, emit, checkpoint)
    finally:
        stream.close()
    return seed_output


def load_rows(path):
    """读取训练过程的 JSONL 记录。"""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def max_checkpoint_difference(left, right, key):
    """计算两个 checkpoint 对应网络参数的最大绝对差。"""
    left_state, right_state = left[key], right[key]
    return max(
        float((left_state[name] - right_state[name]).abs().max())
        for name in left_state
    )


def replay_checkpoint(settings, checkpoint_path, episodes, evaluation_seed=1, output=None):
    """调用实际重放函数并保存逐时隙记录与汇总。"""
    assert evaluation_seed == 1
    simulator = Simulator(settings)
    policy, args = load_policy(checkpoint_path, settings, simulator.router)
    if output is None:
        output = CHECK_ROOT / "replay" / checkpoint_label(checkpoint_path)
    output.mkdir(parents=True, exist_ok=True)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with (output / "slot_records.jsonl").open("w", encoding="utf-8") as stream:
            summary, _, _ = run_case(settings, policy, args, checkpoint_label(checkpoint_path), episodes, stream)
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        torch.set_num_threads(threads)
    return summary["episode_metrics"]


def compare_evaluations(expected, actual):
    """比较两组固定回合的共同数值指标。"""
    if len(expected) != len(actual):
        raise AssertionError(f"评估回合数不一致：训练内 {len(expected)}，重放 {len(actual)}")
    comparisons = []
    for index, (left, right) in enumerate(zip(expected, actual)):
        fields = sorted(
            key for key, value in left.items()
            if key in right
            and isinstance(value, (int, float))
            and isinstance(right[key], (int, float))
        )
        comparisons.append({
            "episode": index,
            "max_abs_difference": max(
                (abs(float(left[key]) - float(right[key])) for key in fields),
                default=0.0,
            ),
            "fields": {
                key: {
                    "training": left[key],
                    "replay": right[key],
                    "abs_difference": abs(float(left[key]) - float(right[key])),
                }
                for key in fields
            },
        })
    if any(row["max_abs_difference"] > 1e-6 for row in comparisons):
        raise AssertionError("checkpoint 确定性重放与训练内评估不一致。")
    return comparisons


def run_smoke(settings, args):
    """运行两 worker、两回合采样的联合冒烟。"""
    smoke_args = copy.deepcopy(args)
    smoke_args.episodes_per_update = 2
    smoke_args.rollout_workers = 2
    smoke_args.evaluation_interval = 1
    smoke_args.evaluation_episodes = 10
    output = SMOKE_ROOT
    seed_output = run_training_case(settings, smoke_args, output, 2)
    rows = load_rows(seed_output / "metrics.jsonl")
    updates = [row for row in rows if row["kind"] == "update"]
    required = (
        "flight_policy_loss", "flight_entropy", "flight_approx_kl",
        "flight_clip_fraction", "flight_grad_norm",
        "placement_policy_loss", "placement_entropy", "placement_approx_kl",
        "placement_clip_fraction", "placement_grad_norm",
        "value_loss", "critic_grad_norm",
    )
    for row in updates:
        for field in required:
            value = row[field]
            assert isinstance(value, (int, float)) and np.isfinite(value), field
        assert row["invalid_placements"] == 0
    assert len(updates) == 2
    return {
        "updates": len(updates),
        "evaluation_episodes": sum(row["kind"] == "evaluation_episode" for row in rows),
        "invalid_placements": [row["invalid_placements"] for row in updates],
        "update_metrics": updates,
        "seed_output": str(seed_output),
    }


def run_resume_check(settings, args):
    """比较连续两次更新与一次更新后续训的 checkpoint。"""
    continuous_args = copy.deepcopy(args)
    continuous_args.episodes_per_update = 2
    continuous_args.rollout_workers = 2
    continuous_args.evaluation_interval = 1
    continuous_args.evaluation_episodes = 10
    continuous_output = CHECK_ROOT / "continuous"
    continuous_seed = run_training_case(
        settings, continuous_args, continuous_output, 2,
    )

    resumed_args = copy.deepcopy(continuous_args)
    resumed_output = CHECK_ROOT / "resumed"
    first_seed = run_training_case(
        settings, resumed_args, resumed_output, 1,
    )
    first_checkpoint = torch.load(
        first_seed / "checkpoints/checkpoint_0001.pt",
        map_location="cpu", weights_only=False,
    )
    resumed_seed = run_training_case(
        settings, resumed_args, resumed_output, 2,
        checkpoint=first_checkpoint, append=True,
    )

    continuous_checkpoint = torch.load(
        continuous_seed / "checkpoints/checkpoint_0002.pt",
        map_location="cpu", weights_only=False,
    )
    resumed_checkpoint = torch.load(
        resumed_seed / "checkpoints/checkpoint_0002.pt",
        map_location="cpu", weights_only=False,
    )
    differences = {
        key: max_checkpoint_difference(
            continuous_checkpoint, resumed_checkpoint, key,
        )
        for key in ("flight_actor", "placement_actor", "critic")
    }
    assert continuous_checkpoint["next_episode"] == resumed_checkpoint["next_episode"]
    assert all(value <= 1e-6 for value in differences.values())

    continuous_rows = load_rows(continuous_seed / "metrics.jsonl")
    resumed_rows = load_rows(resumed_seed / "metrics.jsonl")
    continuous_episodes = [
        row["episode"] for row in continuous_rows if row["kind"] == "train_episode"
    ]
    resumed_episodes = [
        row["episode"] for row in resumed_rows if row["kind"] == "train_episode"
    ]
    assert continuous_episodes == resumed_episodes

    replay = replay_checkpoint(
        load_settings(PROJECT_ROOT / "config"),
        continuous_seed / "checkpoints/checkpoint_0002.pt",
        range(10),
    )
    internal = [
        row for row in continuous_rows
        if row["kind"] == "evaluation_episode" and row["update"] == 2
    ]
    internal.sort(key=lambda row: row["episode"])
    replay_comparison = compare_evaluations(
        [row for row in internal],
        replay,
    )
    return {
        "continuous_next_episode": continuous_checkpoint["next_episode"],
        "resumed_next_episode": resumed_checkpoint["next_episode"],
        "continuous_episode_ids": continuous_episodes,
        "resumed_episode_ids": resumed_episodes,
        "checkpoint_max_abs_difference": differences,
        "replay_comparison": replay_comparison,
        "continuous_output": str(continuous_seed),
        "resumed_output": str(resumed_seed),
    }


def find_regression_checkpoints():
    """查找现有 S1、B、S2 checkpoint；缺失项保留明确记录。"""
    expected = {
        ("actor", "heft"): "S1 actor+heft",
        ("actor", "heft_uav"): "B actor+heft_uav",
        ("follow", "actor"): "S2 follow+actor",
    }
    found = {mode: [] for mode in expected}
    errors = []
    latest_by_run = {}
    for path in (PROJECT_ROOT / "output/runs").glob("**/checkpoints/checkpoint_*.pt"):
        run_path = path.parent.parent.parent
        current = latest_by_run.get(run_path)
        if current is None or path.stat().st_mtime > current.stat().st_mtime:
            latest_by_run[run_path] = path
    for path in latest_by_run.values():
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            args = checkpoint_args(checkpoint["args"])
        except Exception as error:
            errors.append({"checkpoint": str(path), "status": "load_failed", "error": repr(error)})
            print(f"checkpoint 加载失败：{path}: {error!r}", file=sys.stderr)
            continue
        mode = (args.flight, args.placement)
        if mode in found:
            found[mode].append((path.stat().st_mtime, path))
    return {expected[mode]: max(paths)[1] if paths else None
            for mode, paths in found.items()}, errors


REGRESSION_PROBE = 'import json, sys\nfrom pathlib import Path\nimport numpy as np\nimport torch\nfrom environment_v2.settings import load_settings\nfrom environment_v2.simulator import Simulator\nfrom methods_v2.ers import ERS\nfrom methods_v2.mappo.features import FeatureBuilder\nfrom methods_v2.mappo.policy import Policy, checkpoint_args\nfrom methods_v2.baselines.policies import choose_heft, choose_heft_uav, follow_users\nfrom experiments_v2.runs.metrics import EpisodeMetrics\nfrom methods_v2.mappo.reward import compute_reward\nfrom dataclasses import replace\n\ndef encode(value):\n    if isinstance(value, (np.ndarray, torch.Tensor)): return value.tolist()\n    if isinstance(value, dict): return {str(key): encode(item) for key, item in value.items()}\n    if isinstance(value, (list, tuple)): return [encode(item) for item in value]\n    if isinstance(value, np.generic): return value.item()\n    return value\n\ntorch.set_num_threads(1)\ncheckpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)\nargs = checkpoint_args(checkpoint["args"])\nsettings = load_settings(Path(sys.argv[2]))\nsimulator = Simulator(settings)\nbuilder = FeatureBuilder(settings, ERS(simulator.router, settings), args.user_info)\ntorch.manual_seed(args.train_seed)\npolicy = Policy(builder, args)\nresult = {"initial_actor": encode(policy.actor.state_dict()), "initial_critic": encode(policy.critic.state_dict()), "initial_rng": encode(torch.get_rng_state())}\nfor source in ("initial", "checkpoint"):\n    if source == "checkpoint":\n        policy.actor.load_state_dict(checkpoint["actor"])\n        policy.critic.load_state_dict(checkpoint["critic"])\n    policy.actor.eval(); policy.critic.eval()\n    for deterministic in (True, False):\n        generator = torch.Generator().manual_seed(20261115)\n        flight_rng = np.random.default_rng(np.random.SeedSequence([1, 0, 101]))\n        snapshot = simulator.reset(1, 0)\n        rows = []\n        metrics = EpisodeMetrics()\n        while snapshot is not None:\n            features = builder.build(snapshot)\n            action, sample, _ = policy.act(features, generator, deterministic=deterministic)\n            if args.flight == "follow":\n                flight, placements = follow_users(snapshot, settings, flight_rng), action\n            else:\n                flight = action\n                placements = {"heft": choose_heft, "heft_uav": choose_heft_uav}[args.placement](snapshot, builder.ers)\n            rows.append({"slot": snapshot.slot, "flight": encode(flight), "placements": encode(placements), "rng": encode(generator.get_state()), "flight_rng": encode(flight_rng.bit_generator.state)})\n            before = replace(snapshot, uav_positions=snapshot.uav_positions.copy(), ue_positions=snapshot.ue_positions.copy())\n            step, snapshot = simulator.step(flight, placements)\n            metrics.add(before, step, placements)\n            metrics.reward += compute_reward(step, settings.scheduling.deadline_s, args.expected_arrivals)\n        result[f"{source}_{deterministic}"] = {"actions": rows, "metrics": metrics.report()}\nPath(sys.argv[3]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")\n'


def compare_old_mode(checkpoint, reference_root, output):
    """用独立进程比较旧代码与当前代码的初始化、动作和随机序列。"""
    if reference_root is None:
        return {"status": "missing_reference_code", "required": "--reference-root 修改前完整代码目录"}
    target = output / checkpoint_label(checkpoint)
    target.mkdir(parents=True, exist_ok=True)
    records = []
    for label, root in (("before", reference_root), ("after", PROJECT_ROOT)):
        path = (target / f"{label}.json").resolve()
        subprocess.run([sys.executable, "-c", REGRESSION_PROBE, str(checkpoint.resolve()),
                        str(PROJECT_ROOT / "config"), str(path)], cwd=root, check=True)
        records.append(json.loads(path.read_text(encoding="utf-8")))
    differences = [key for key in records[0] if records[0][key] != records[1][key]]
    result = {"status": "failed" if differences else "matched", "different_sections": differences,
              "reference_root": str(reference_root), "records": str(target)}
    (target / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run_regression_replays(settings, reference_root):
    """对现有单 actor 模式各选一个 checkpoint 重放固定回合。"""
    results = {}
    checkpoints, errors = find_regression_checkpoints()
    results["load_errors"] = errors
    output = CHECK_ROOT / "regression"
    output.mkdir(parents=True, exist_ok=True)
    for name, path in checkpoints.items():
        if path is None:
            results[name] = {"status": "unresolved_load_errors" if errors else "missing_checkpoint"}
            continue
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            copy_config(PROJECT_ROOT / "config", PROJECT_ROOT / "config/methods/mappo.toml",
                        output / checkpoint_label(path), checkpoint_args(checkpoint["args"]))
            metrics = replay_checkpoint(settings, path, [0], evaluation_seed=1,
                                        output=output / checkpoint_label(path) / "replay")
            metrics_path = path.parent.parent / "metrics.jsonl"
            baseline = [
                row for row in load_rows(metrics_path)
                if row.get("kind") == "evaluation_episode"
                and row.get("update") == checkpoint.get("update")
                and row.get("seed") == 1
                and row.get("episode") == 0
            ]
            results[name] = {
                "status": "replayed",
                "code_comparison": compare_old_mode(path, reference_root, output),
                "checkpoint": str(path),
                "evaluation": metrics[0],
                "reference_comparison": (
                    compare_evaluations(baseline, metrics) if baseline else None
                ),
                "reference_status": "matched_saved_evaluation" if baseline else "missing_saved_evaluation",
            }
        except Exception as error:
            results[name] = {
                "status": "failed",
                "checkpoint": str(path),
                "error": repr(error),
            }
    (output / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def run_capacity_check(settings, args):
    """执行一次 32 回合、每回合 200 时隙的联合更新。"""
    capacity_args = copy.deepcopy(args)
    capacity_args.episodes_per_update = 32
    capacity_args.rollout_workers = 32
    capacity_args.ppo_epoch = 15
    capacity_args.num_mini_batch = 1
    capacity_args.evaluation_interval = 10**9
    output = CHECK_ROOT / "capacity"
    seed_output = run_training_case(settings, capacity_args, output, 1)
    rows = load_rows(seed_output / "metrics.jsonl")
    episodes = [row for row in rows if row["kind"] == "train_episode"]
    update = next(row for row in rows if row["kind"] == "update")
    slot_counts = [row.get("slot_count") for row in episodes]
    reward_counts = [row.get("reward_count") for row in episodes]
    value_counts = [row.get("value_count") for row in episodes]
    result = {
        "episodes": len(episodes),
        "workers": capacity_args.rollout_workers,
        "slot_counts": slot_counts,
        "reward_counts": reward_counts,
        "value_counts": value_counts,
        "placement_tasks": update.get("placement_tasks"),
        "sampling_s": update["sampling_s"],
        "update_s": update["update_s"],
        "training_peak_rss_mb": update.get("training_peak_rss_mb"),
        "parent_peak_rss_mb": update.get("parent_peak_rss_mb"),
        "seed_output": str(seed_output),
    }
    assert len(episodes) == 32
    assert slot_counts == [200] * 32
    assert reward_counts == [200] * 32
    assert value_counts == [200] * 32
    return result


def main():
    """运行联合样本、更新、续训、回归和容量检查。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, help="修改前完整代码目录，用于单 actor 回归")
    options = parser.parse_args()
    CHECK_ROOT.mkdir(parents=True, exist_ok=True)
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    settings = load_settings(PROJECT_ROOT / "config")
    args = load_joint_args()

    layout = check_buffer_layout()
    simulator, builder, policy = build_policy(settings, args)
    samples, values = collect_probe_samples(
        settings, args, policy, simulator, builder,
    )
    batch = make_training_batch(samples, values, args)
    update_check = check_probabilities_and_update(policy, args, batch)

    smoke = run_smoke(settings, args)
    resume = run_resume_check(settings, args)
    regression = run_regression_replays(settings, options.reference_root)
    capacity = run_capacity_check(settings, args)

    figures = CHECK_ROOT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    save_health(CHECK_ROOT, [("joint smoke", load_seed_rows(SMOKE_ROOT))])

    (CHECK_ROOT / "evaluation_config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "buffer_layout": layout,
        "probability_and_gradient_check": update_check,
        "smoke": smoke,
        "resume_and_replay": resume,
        "single_actor_regression": regression,
        "capacity": capacity,
        "evaluation_config": str(CHECK_ROOT / "evaluation_config.json"),
        "figures": [str(figures / "training_health.png")],
    }
    summary_path = CHECK_ROOT / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"检查报告：{summary_path}")


if __name__ == "__main__":
    main()

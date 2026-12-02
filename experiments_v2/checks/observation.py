"""核对MLP观测处理的梯度边界、相同初始化及默认路径回归。"""

import argparse
import copy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import tomllib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.settings import load_settings
from environment_v2.simulator import Simulator
from experiments_v2.runs import train
from methods_v2.ers import ERS
from methods_v2.learning.mappo import MAPPO
from methods_v2.mappo.buffer import JointRolloutBuffer
from methods_v2.mappo.features import FeatureBuilder
from methods_v2.mappo.policy import Policy, checkpoint_args


def make_policy(builder, args, policy_class=Policy):
    """固定模型初始化随机数，保留各结构原有参数创建顺序。"""
    torch.manual_seed(412)
    return policy_class(builder, args)


def collect(policy, builder, settings, args):
    """调用真实采样入口建立含GAE数据的联合buffer。"""
    simulator = Simulator(settings)
    train.worker_state = simulator, builder, policy, args
    states = train.numpy_state(policy.flight_actor), train.numpy_state(policy.placement_actor)
    buffer = JointRolloutBuffer(args)
    samples = []
    for episode in range(2):
        result = train.collect_episode((10, episode, states, train.numpy_state(policy.critic), False))
        assert result["metrics"].invalid == 0
        for sample in result["samples"]:
            assert sample["flight"].shape == (settings.uav.count, 2)
            actions = sample["placements"].ravel()
            assert sample["available_actions"][np.arange(len(actions)), actions].all()
        buffer.add_episode(result["samples"], result["rewards"], result["values"])
        samples.extend(result["samples"])
    return buffer, samples


def parameters(policy):
    """复制三个网络的真实参数，供更新前后数值比较。"""
    return {f"{role}.{name}": value.detach().clone()
            for role in ("flight_actor", "placement_actor", "critic")
            for name, value in getattr(policy, role).named_parameters()}


def check_boundaries(policy, before, args):
    """确认N侧观测编码、动作头、H侧及Critic的实际更新范围。"""
    rows = {}
    for role, encoder in (("flight_actor", args.flight_encoder),
                          ("placement_actor", args.placement_actor), ("critic", "critic")):
        module = getattr(policy, role)
        changes = {name: float((value.detach() - before[f"{role}.{name}"]).abs().max())
                   for name, value in module.named_parameters()}
        assert all(torch.isfinite(value).all() for value in module.parameters())
        assert all(torch.isfinite(value.grad).all() for value in module.parameters() if value.grad is not None)
        if encoder == "mlp":
            base = list(module.base.parameters())
            if args.observation_mode == "raw":
                assert not base
                if role == "flight_actor":
                    assert module.flight.fc_mean.in_features == 32
                else:
                    assert module.scorer.mlp.fc1[0].in_features == 48
            else:
                if args.observation_mode in ("detach", "frozen"):
                    assert all(value.grad is None for value in base)
                    assert all(changes[name] == 0 for name in changes if name.startswith("base."))
                else:
                    assert any(value.grad is not None and value.grad.abs().max() > 0 for value in base)
                    assert any(delta > 0 for name, delta in changes.items() if name.startswith("base."))
                assert all(value.requires_grad == (args.observation_mode != "frozen") for value in base)
            assert any(delta > 0 for name, delta in changes.items() if not name.startswith("base."))
        else:
            assert any(delta > 0 for delta in changes.values())
            if encoder == "hgnn":
                assert any(delta > 0 for name, delta in changes.items() if name.startswith("encoder."))
                if role == "flight_actor":
                    assert any(delta > 0 for name, delta in changes.items() if name.startswith("base."))
        if role == "flight_actor":
            assert changes["flight.log_std"] > 0
            assert changes["flight.fc_mean.weight"] > 0
        if role == "placement_actor":
            assert any(delta > 0 for name, delta in changes.items() if name.startswith("scorer."))
            assert changes["placement.linear.weight"] > 0
        rows[role] = changes
    return rows


def check_restore(policy, args, builder, output):
    """从真实checkpoint重建模型，核对权重及冻结状态。"""
    path = output / "restore.pt"
    state = dict(args=vars(args), **{role: getattr(policy, role).state_dict()
                                   for role in ("flight_actor", "placement_actor", "critic")})
    torch.save(state, path)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    restored = Policy(builder, checkpoint_args(saved["args"]))
    for role in ("flight_actor", "placement_actor", "critic"):
        getattr(restored, role).load_state_dict(saved[role])
    left, right = parameters(policy), parameters(restored)
    assert left.keys() == right.keys()
    assert all(torch.equal(value, right[name]) for name, value in left.items())
    for role, mode in (("flight_actor", args.flight_encoder), ("placement_actor", args.placement_actor)):
        if mode == "mlp":
            assert all(p.requires_grad == (args.observation_mode != "frozen")
                       for p in getattr(restored, role).base.parameters())


def main():
    """在隔离服务器副本验证十二种路径及三组detach/frozen等价性。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method-config", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with options.method_config.open("rb") as stream:
        original = checkpoint_args(tomllib.load(stream))
    original.device, original.ppo_epoch, original.num_mini_batch = "cuda", 1, 1
    original.train_seed = 10
    settings = load_settings(options.config)
    settings = settings._replace(scheduling=replace(settings.scheduling, arrival_slots=6))
    builder = FeatureBuilder(settings, ERS(Simulator(settings).router, settings), "full")
    spec = importlib.util.spec_from_file_location("observation_reference",
                                                 options.reference_root / "methods_v2/mappo/policy.py")
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    report = dict(cases=[], equivalence=[], regression=[])
    for flight, placement, code in (("mlp", "mlp", "NN"), ("mlp", "hgnn", "NH"),
                                    ("hgnn", "mlp", "HN")):
        policies = {}
        for mode in ("train", "raw", "detach", "frozen"):
            args = copy.deepcopy(original)
            args.flight_encoder, args.placement_actor, args.observation_mode = flight, placement, mode
            policy = make_policy(builder, args)
            before = parameters(policy)
            buffer, samples = collect(policy, builder, settings, args)
            if mode == "train":
                old = make_policy(builder, args, previous.Policy)
                assert all(torch.equal(value, parameters(old)[name]) for name, value in before.items())
                old_buffer, old_samples = collect(old, builder, settings, args)
                for left, right in zip(samples, old_samples):
                    for name in ("flight", "placements", "flight_log_probs", "placement_log_probs"):
                        np.testing.assert_array_equal(left[name], right[name])
                old_losses = MAPPO(old, args).train(old_buffer, np.random.default_rng(41))
            trainer = MAPPO(policy, args)
            losses = trainer.train(buffer, np.random.default_rng(41))
            assert all(np.isfinite(value) for value in losses.values())
            rows = check_boundaries(policy, before, args)
            check_restore(policy, args, builder, options.output)
            if mode == "train":
                error = max(float((value - parameters(old)[name]).abs().max())
                            for name, value in parameters(policy).items())
                assert error < 1e-6
                for name in ("flight_policy_loss", "placement_policy_loss", "value_loss"):
                    assert abs(losses[name] - old_losses[name]) < 1e-6
                report["regression"].append(dict(code=code, parameter_max_error=error))
            policies[mode] = dict(initial=before, final=parameters(policy), samples=samples)
            report["cases"].append(dict(code=code, mode=mode, updates=rows, passed=True))
            print(code, mode, "PASS", flush=True)
        a, b = policies["detach"], policies["frozen"]
        assert a["initial"].keys() == b["initial"].keys()
        assert all(torch.equal(v, b["initial"][n]) for n, v in a["initial"].items())
        for x, y in zip(a["samples"], b["samples"]):
            for name in ("flight", "placements", "flight_log_probs", "placement_log_probs"):
                np.testing.assert_array_equal(x[name], y[name])
        error = max(float((v - b["final"][n]).abs().max()) for n, v in a["final"].items())
        assert error < 1e-6
        report["equivalence"].append(dict(code=code, initial_max_error=0.0,
                                          forward_max_error=0.0, update_max_error=error))
    assert checkpoint_args({}).observation_mode == "train"
    report["passed"] = True
    (options.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("OBSERVATION_PASS", flush=True)


if __name__ == "__main__":
    main()

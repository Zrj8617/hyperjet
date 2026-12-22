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


def fixed_frames(settings, args):
    """用真实事件留下 UE、UAV 两类积压，再取得有任务和空任务帧。"""
    from experiments_v2.checks.slot_runtime import make_dag
    from experiments_v2.runs.worker import Environment

    world = Environment(settings, args)
    world.reset(7, 1)
    snapshot = world.snapshot
    owner, users = next(
        (owner, users) for owner in range(settings.uav.count)
        if len(users := np.flatnonzero((snapshot.manager_uav == owner) & snapshot.coverage[:, owner])) >= 2
    )
    ue, other = map(int, users[:2])
    f_ue, f_uav = settings.user.cpu_frequency_hz, settings.uav.cpu_frequency_hz
    old = [
        make_dag(100, 0., 5., [3.5 * f_ue, .25 * f_uav], ue=ue, inputs=[0., 4e8]),
        make_dag(101, 0., 5., [.05 * f_uav, 3.5 * f_uav], ue=other,
                 inputs=[1e4, 1e4], outputs=[4e8, 1.]),
    ]
    nodes = (None, owner, *(int(node) for node in np.flatnonzero(snapshot.uav_adjacency[owner]) if node != owner))
    snapshot = replace(snapshot, new_dags=old, candidates={dag.id: nodes for dag in old})
    world.snapshot = world.env.snapshot = snapshot
    target = make_dag(102, 1., 5.25, [1e8, 1e8], ue=ue,
                      edges=[(0, 1)], inputs=[1e5, 0.], outputs=[1e5, 1e5])
    world.env.arrival.generate = lambda slot, _: [target] if slot == 1 else []
    flight = np.zeros((settings.uav.count, 2))
    world.step((flight, [((100, 0), None), ((100, 1), owner),
                         ((101, 0), owner), ((101, 1), owner)]))
    snapshot = replace(world.snapshot, ue_positions=world.snapshot.ue_positions.copy(),
                       uav_positions=world.snapshot.uav_positions.copy())
    assert owner in snapshot.candidates[102]
    world.step((flight, [((102, 0), None), ((102, 1), None)]))
    empty = world.snapshot
    assert empty.slot == 2 and not empty.new_dags and empty.uav_cpu_backlog_s[owner] > 0.
    return snapshot, empty, target, owner


def pack_samples(args, samples):
    """从真实在线回放入口取 CPU 拼批张量。"""
    from methods_v2.mappo.replay import ReplayBuffer

    buffer = ReplayBuffer(10, args)
    buffer.sequence_length = len(samples)
    for slot, sample in enumerate(samples):
        buffer.add(sample, 0., sample["state"], False, slot, 0, env_id=0, episode=0, slot=slot)
    batch, _, segments = buffer.sample(1, np.random.default_rng(17), len(samples), 0)
    assert segments == [(0, 0)]
    return batch


def inspect_policy(world, snapshot, empty):
    """跟踪采样和回放重算实际进入放置打分网络的张量。"""
    args = world.args
    policy = make_policy(world.builder, args)
    world.snapshot = snapshot
    frame = world.build_frame()
    features = frame["features"]
    world.snapshot = empty
    empty_frame = world.build_frame()
    task_index = features.keys.index((102, 0))
    graph = frame["inputs"].get("graph_inputs")
    score_index = (int(np.flatnonzero(np.concatenate(graph["slot_task_indices"]) == task_index)[0])
                   if graph else task_index)
    seen = []
    hook = policy.placement_actor.scorer.register_forward_pre_hook(
        lambda module, inputs: seen.append(inputs[0].detach().clone())
    )
    try:
        action, sample, _ = policy.act(features, torch.Generator().manual_seed(42), **frame["inputs"])
        sampling, = seen
        seen.clear()
        assert len(action[1]) == len(features.keys)
        empty_action, empty_sample, empty_value = policy.act(
            empty_frame["features"], torch.Generator().manual_seed(42), **empty_frame["inputs"],
        )
        assert empty_action[1] == [] and empty_sample["placement_log_probs"].shape == (0, 1)
        assert empty_action[0].shape == (world.settings.uav.count, 2) and np.isfinite(empty_action[0]).all()
        assert np.isfinite(empty_value) and not seen
        if graph:
            assert all(len(graph.task_keys) == 0 for graph in empty_frame["inputs"]["flight_graphs"])
        batch = pack_samples(args, [sample, empty_sample])
        columns = 11 if graph else 19
        assert batch["task_features"].shape[-1] == columns
        assert batch["task_counts"].tolist() == [len(features.keys), 0]
        assert torch.equal(batch["states"][1], torch.from_numpy(empty_frame["features"].state))
        policy.prepare_batch(batch, args.critic_chunk_size)
        with torch.no_grad():
            if graph:
                first, last, start, end = batch["placement_chunks"][0]
                policy.evaluate_placement_chunk(batch, start, end, first, last)
            else:
                policy.evaluate_placement_chunk(batch, 0, len(features.keys))
            packed, = seen
            empty_batch = pack_samples(args, [empty_sample])
            assert tuple(empty_batch["task_features"].shape) == (0, world.settings.uav.count + 1, columns)
            policy.prepare_batch(empty_batch, args.critic_chunk_size)
            if graph:
                fly_logp, _ = policy.evaluate_flight_chunk(empty_batch, 0, world.settings.uav.count)
                value = policy.evaluate_values(empty_batch)
            else:
                value, fly_logp, _ = policy.evaluate_actions(empty_batch)
            assert torch.isfinite(fly_logp).all() and tuple(fly_logp.shape) == (world.settings.uav.count, 1)
            assert tuple(value.shape) == (1, 1) and torch.isfinite(value).all()
        np.testing.assert_allclose(empty_value, value.item(), rtol=1e-6, atol=1e-7)
        target = batch["task_features"][score_index]
        assert torch.equal(target, sampling[score_index, :, -columns:])
        assert torch.equal(target, packed[score_index, :, -columns:])
        return dict(
            columns=columns, width=sampling.shape[-1], sampling=sampling[score_index, :, -3:].tolist(),
            packed=target[:, -3:].tolist(), scorer=packed[score_index, :, -3:].tolist(),
            empty=dict(placement_shape=list(empty_sample["placements"].shape),
                       placement_logp_shape=list(empty_sample["placement_log_probs"].shape),
                       flight_shape=list(empty_action[0].shape), value_shape=list(value.shape),
                       sample_value=empty_value, batch_value=value.item()),
        ), features
    finally:
        hook.remove()


def check_cross_slot(output):
    """核对 NNM 和 HHM 共用一帧、同一任务及候选输入。"""
    from experiments_v2.runs.online import build_args
    from experiments_v2.runs.worker import Environment

    torch.set_num_threads(1)
    settings = load_settings(ROOT / "config")
    args = build_args(device="cpu", flight="actor", placement="actor", critic="mlp",
                      flight_encoder="mlp", placement_actor="mlp", observation_mode="raw",
                      placement_direct_obs=False, reward_mode="cross_slot")
    snapshot, empty, dag, owner = fixed_frames(settings, args)
    raw, raw_features = inspect_policy(Environment(settings, args), snapshot, empty)
    graph_args = copy.deepcopy(args)
    graph_args.flight_encoder = graph_args.placement_actor = "hgnn"
    graph, graph_features = inspect_policy(Environment(settings, graph_args), snapshot, empty)
    np.testing.assert_array_equal(raw_features.observations, graph_features.observations)
    np.testing.assert_array_equal(raw_features.state, graph_features.state)
    np.testing.assert_array_equal(raw_features.available_actions, graph_features.available_actions)
    assert raw["sampling"] == raw["packed"] == raw["scorer"] == graph["sampling"] == graph["packed"] == graph["scorer"]
    ue = dag.ue_id
    raw_values = [dag.deadline_duration_s, snapshot.ue_cpu_backlog_s[ue],
                  snapshot.ue_tx_backlog_bits[ue]]
    uav_values = [dag.deadline_duration_s, snapshot.uav_cpu_backlog_s[owner],
                   snapshot.uav_tx_backlog_bits[owner]]
    assert min(*raw_values, *uav_values) > 0.
    ue_scaled = raw_values[:2] + [raw_values[2] / 1e6]
    uav_scaled = uav_values[:2] + [uav_values[2] / 1e6]
    np.testing.assert_array_equal(np.float32(ue_scaled), raw["sampling"][0])
    np.testing.assert_array_equal(np.float32(uav_scaled), raw["sampling"][owner + 1])
    summary = dict(
        slot=snapshot.slot, task=[dag.id, 0], owner=owner, ue=ue,
        ue_raw=raw_values, uav_raw=uav_values,
        ue_scaled=ue_scaled, uav_scaled=uav_scaled,
        max_candidate_difference=0., max_flight_observation_difference=0.,
        max_critic_input_difference=0., observation_shape=list(raw_features.observations.shape),
        critic_shape=list(raw_features.state.shape), empty_uav_cpu_s=empty.uav_cpu_backlog_s[owner],
        NNM=raw, HHM=graph,
    )
    # 全局图也读取同一份步首时间，验证共享训练和持久 worker 两个入口。
    graph_args.critic = "hgnn"
    global_world = Environment(settings, graph_args)
    for slot in (200, 203):
        global_world.snapshot = replace(empty, slot=slot)
        frame = global_world.build_frame()
        expected = np.float32((204 - slot) / 204)
        shared = train.build_global_inputs(global_world.snapshot, frame["features"],
                                           global_world.graph_builder, settings)
        assert frame["features"].state[-1] == frame["inputs"]["global_stats"][-1] == expected
        assert shared["global_stats"][-1] == expected
        summary["time_" + str(slot)] = float(expected)
    output.mkdir(parents=True, exist_ok=True)
    (output / "inputs.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    """在隔离服务器副本验证十二种路径及三组detach/frozen等价性。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-slot", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--method-config", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.cross_slot:
        check_cross_slot(options.output or ROOT / "output/checks/observation")
        return
    if not all((options.config, options.method_config, options.reference_root, options.output)):
        parser.error("原观测回归需要 --config、--method-config、--reference-root 和 --output")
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

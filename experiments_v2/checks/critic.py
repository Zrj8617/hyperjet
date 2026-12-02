"""本地核对全局 HGNN Critic、分块价值更新及原 MLP 路径。"""

import argparse
import copy
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import sys
import tomllib
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.settings import load_settings
from environment_v2.simulator import Simulator
from experiments_v2.runs import train as run
from methods_v2.baselines.policies import choose_greedy
from methods_v2.ers import ERS
from methods_v2.hypergraph.graph import GraphBuilder
from methods_v2.hypergraph.types import HyperedgeType, MemberRole
from methods_v2.learning import mappo as learning
from methods_v2.mappo import buffer as buffers
from methods_v2.mappo.policy import Policy, checkpoint_args
from methods_v2.mappo.features import FeatureBuilder


def load_reference(name, path):
    """加载实施门禁三前保存的本地代码。"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def local_memory():
    """为 Windows 本地检查读取真实工作集，训练代码仍沿用 Linux 入口。"""
    import psutil

    memory = psutil.Process().memory_info()
    return dict(rss_mb=memory.rss / 1024 ** 2, peak_rss_mb=memory.peak_wset / 1024 ** 2)


def make_snapshots(settings):
    """保存五个真实时隙，并加入一个无新任务的正常输入。"""
    simulator = Simulator(settings)
    snapshot = simulator.reset(10, 0)
    ers = ERS(simulator.router, settings)
    snapshots = []
    for _ in range(5):
        snapshots.append(copy.deepcopy(snapshot))
        _, snapshot = simulator.step(np.zeros((settings.uav.count, 2)), choose_greedy(snapshot, ers))
    snapshots[1] = replace(snapshots[1], new_dags=[], candidates={})
    return snapshots


def make_batch(policy, args, builder, snapshots, buffer_module=buffers):
    """走真实采样及三类 buffer 的打包入口，保留时隙打乱顺序。"""
    graph_builder = GraphBuilder(builder.settings, builder.ers, args.hypergraph)
    samples, values = [], []
    generator = torch.Generator().manual_seed(73)
    for snapshot in snapshots:
        features = builder.build(snapshot)
        inputs = {}
        if args.placement == "actor" and args.placement_actor == "hgnn":
            inputs["graph_inputs"] = run.build_graph_inputs(snapshot, features, graph_builder)
        if getattr(args, "critic", "mlp") == "hgnn":
            inputs.update(run.build_global_inputs(snapshot, features, graph_builder, builder.settings))
        _, sample, value = policy.act(features, generator, **inputs)
        samples.append(sample)
        values.append(value)
    buffer_class = (buffer_module.JointRolloutBuffer if policy.joint else
                    buffer_module.FlightRolloutBuffer if args.flight == "actor" else
                    buffer_module.PlacementRolloutBuffer)
    buffer = buffer_class(args)
    buffer.samples = samples
    buffer.value_preds = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    buffer.returns = np.linspace(-2.0, 1.5, len(samples), dtype=np.float32).reshape(-1, 1)
    advantages = np.linspace(-0.7, 0.8, len(samples), dtype=np.float32).reshape(-1, 1)
    batch = next(buffer.feed_forward_generator(advantages, np.random.default_rng(19)))
    return batch, samples


def check_readout(policy, builder, args, snapshots):
    """独立核对三类均值、五项统计、空任务及六类边的前反向。"""
    graph_builder = GraphBuilder(builder.settings, builder.ers, args.hypergraph)
    inputs = [run.build_global_inputs(s, builder.build(s), graph_builder, builder.settings)
              for s in snapshots]
    graphs = [item["global_graph"] for item in inputs]
    stats = torch.from_numpy(np.stack([item["global_stats"] for item in inputs]))
    for snapshot, graph, row in zip(snapshots, graphs, stats.numpy()):
        cycles = sum(float(c) for dag in snapshot.new_dags for c in dag.cpu_cycles)
        expected = np.array((
            len({dag.id for dag in snapshot.new_dags}) / builder.scales.dags,
            sum(dag.id not in snapshot.candidates for dag in snapshot.new_dags) / builder.scales.dags,
            sum(dag.num_tasks for dag in snapshot.new_dags) / builder.scales.tasks,
            cycles / builder.scales.global_cycles,
            (builder.settings.scheduling.arrival_slots - snapshot.slot)
            / builder.settings.scheduling.arrival_slots,
        ), dtype=np.float32)
        np.testing.assert_array_equal(row, expected)
        assert len(graph.task_keys) == sum(dag.num_tasks for dag in snapshot.new_dags)
    assert stats[0, 1] > 0
    assert torch.count_nonzero(stats[1, :4]) == 0
    captured = {}
    encoder_hook = policy.critic.encoder.register_forward_hook(
        lambda module, inputs, output: captured.update(hidden=output))
    head_hook = policy.critic.value_head.register_forward_pre_hook(
        lambda module, inputs: captured.update(readout=inputs[0]))
    values = policy.critic(graphs, stats)
    encoder_hook.remove()
    head_hook.remove()
    readout = captured["readout"]
    assert values.shape == (len(graphs), 1) and readout.shape == (len(graphs), 197)
    offset = 0
    for i, graph in enumerate(graphs):
        for kind, name in enumerate(("uav", "ue", "task")):
            nodes = list(getattr(graph, name + "_indices").values())
            expected = (captured["hidden"][[v + offset for v in nodes]].mean(0)
                        if nodes else torch.zeros(args.hidden_size))
            torch.testing.assert_close(readout[i, kind * 64:(kind + 1) * 64], expected)
        offset += graph.num_nodes
    assert torch.count_nonzero(readout[1, 128:192]) == 0
    assert torch.equal(readout[:, 192:], stats)
    values.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.critic.parameters() if p.grad is not None)
    assert policy.critic.encoder.task_projection.weight.grad.abs().max() > 0
    policy.critic.zero_grad()
    policy.critic([graphs[1]], stats[1:2]).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.critic.parameters() if p.grad is not None)
    graph = graphs[0]
    simulated = replace(
        graph,
        incidence_nodes=np.concatenate((graph.incidence_nodes, np.arange(graph.num_nodes))),
        incidence_edges=np.concatenate((graph.incidence_edges,
                                        np.full(graph.num_nodes, len(graph.edge_types)))),
        incidence_roles=np.concatenate((graph.incidence_roles,
                                        np.full(graph.num_nodes, MemberRole.PARTITION_MEMBER))),
        edge_types=np.append(graph.edge_types, HyperedgeType.PARTITION),
    )
    assert set(simulated.edge_types) == set(range(6))
    policy.critic.zero_grad()
    policy.critic([simulated], stats[:1]).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.critic.parameters() if p.grad is not None)
    return dict(readout_dim=197, empty_tasks=True, finite_gradients=True,
                statistics=True, uncovered_dags=True, simulated_partition=True)


def check_chunks(policy, args, batch):
    """将两时隙分块与整批原价值损失独立比较。"""
    current = copy.deepcopy(args)
    current.critic_chunk_size = 2
    current.value_loss_coef = 0.7
    current.huber_delta = 0.3
    current.max_grad_norm = 1e6
    part = learning.MAPPO(copy.deepcopy(policy), current)
    whole = learning.MAPPO(copy.deepcopy(policy), current)
    warmup = torch.tensor([[-1.2], [0.4], [1.8]])
    part.value_normalizer.update(warmup)
    whole.value_normalizer.update(warmup)
    calls = []
    forward = part.policy.evaluate_values

    def evaluate(batch, start=None, end=None):
        calls.append(end - start)
        return forward(batch, start, end)

    part.policy.evaluate_values = evaluate
    with patch.object(part.value_normalizer, "update", wraps=part.value_normalizer.update) as update:
        part_loss, _, _ = part.update_graph_critic(batch)
        assert update.call_count == 1
        assert torch.equal(update.call_args.args[0], batch["returns"])
    whole.critic_optimizer.zero_grad()
    values = whole.policy.evaluate_values(batch)
    whole_loss = whole.cal_value_loss(values, batch["value_preds"], batch["returns"])
    (whole_loss * current.value_loss_coef).backward()
    torch.nn.utils.clip_grad_norm_(whole.policy.critic.parameters(), current.max_grad_norm)
    whole.critic_optimizer.step()
    error = 0.0
    for (name, left), (other, right) in zip(part.policy.critic.named_parameters(),
                                          whole.policy.critic.named_parameters()):
        assert name == other and (left.grad is None) == (right.grad is None)
        if left.grad is not None:
            error = max(error, (left.grad - right.grad).abs().max().item())
            torch.testing.assert_close(left.grad, right.grad, atol=2e-6, rtol=2e-4)
    for name, value in part.value_normalizer.state_dict().items():
        assert torch.equal(value, whole.value_normalizer.state_dict()[name])
    loss_error = abs(part_loss.item() - whole_loss.item())
    assert loss_error < 1e-6 and calls == [2, 2, 1]
    return dict(chunks=calls, gradient_max_error=error, value_loss_error=loss_error,
                value_loss=whole_loss.item(), valuenorm_exact=True)


def assert_parameters(left, right):
    """逐项核对策略参数完全相等。"""
    for name in ("flight_actor", "placement_actor") if left.joint else ("actor",):
        for key, value in getattr(left, name).state_dict().items():
            assert torch.equal(value, getattr(right, name).state_dict()[key]), (name, key)
    for key, value in left.critic.state_dict().items():
        assert torch.equal(value, right.critic.state_dict()[key]), key


def check_mlp(args, builder, snapshots, reference):
    """对照改动前代码，检查三种模式的初始化、采样、打包与更新。"""
    old_policy = load_reference("critic_reference_policy", reference / "methods_v2/mappo/policy.py")
    old_buffer = load_reference("critic_reference_buffer", reference / "methods_v2/mappo/buffer.py")
    old_learning = load_reference("methods_v2.learning.critic_reference",
                                  reference / "methods_v2/learning/mappo.py")
    result = []
    with patch.object(old_learning, "process_memory", learning.process_memory):
        for flight, placement, encoder in (("follow", "actor", "hgnn"),
                                            ("actor", "actor", "hgnn"),
                                            ("actor", "heft_uav", "mlp"),
                                            ("follow", "actor", "mlp"),
                                            ("actor", "actor", "mlp")):
            current = copy.deepcopy(args)
            current.flight, current.placement, current.placement_actor = flight, placement, encoder
            current.critic = "mlp"
            torch.manual_seed(247)
            policy = Policy(builder, current)
            torch.manual_seed(247)
            previous = old_policy.Policy(builder, current)
            assert_parameters(policy, previous)
            batch, samples = make_batch(policy, current, builder, snapshots)
            old_batch, old_samples = make_batch(previous, current, builder, snapshots, old_buffer)
            for sample, old_sample in zip(samples, old_samples):
                assert sample.keys() == old_sample.keys()
                for name in sample.keys() - {"local_graphs", "candidate_nodes", "slot_task_indices"}:
                    np.testing.assert_array_equal(sample[name], old_sample[name])
            assert batch.keys() == old_batch.keys()
            for name, value in batch.items():
                if isinstance(value, torch.Tensor):
                    assert torch.equal(value, old_batch[name]), name
            trainer = learning.MAPPO(policy, current)
            old_trainer = old_learning.MAPPO(previous, current)
            losses, _ = trainer.ppo_update(batch)
            old_losses, _ = old_trainer.ppo_update(old_batch)
            assert losses == old_losses
            assert_parameters(policy, previous)
            for name, value in trainer.value_normalizer.state_dict().items():
                assert torch.equal(value, old_trainer.value_normalizer.state_dict()[name])
            result.append(dict(flight=flight, placement=placement, placement_actor=encoder,
                               exact_equal=True))
    assert checkpoint_args({}).critic == "mlp"
    return result


def check_modes(args, builder, snapshots):
    """验证三类策略完整采样、打包与一次 PPO 更新，价值前向限制为两图。"""
    results = []
    for flight, placement, encoder in (("follow", "actor", "hgnn"),
                                        ("actor", "actor", "hgnn"),
                                        ("actor", "heft_uav", "mlp")):
        current = copy.deepcopy(args)
        current.flight, current.placement, current.placement_actor = flight, placement, encoder
        torch.manual_seed(32)
        policy = Policy(builder, current)
        batch, samples = make_batch(policy, current, builder, snapshots)
        order = np.random.default_rng(19).permutation(len(samples))
        assert all(g is samples[i]["global_graph"] for g, i in zip(batch["global_graphs"], order))
        np.testing.assert_array_equal(batch["global_stats"].numpy(),
                                      np.stack([samples[i]["global_stats"] for i in order]))
        assert batch["global_stats"].dtype == torch.float32
        calls = []
        hook = policy.critic.register_forward_pre_hook(
            lambda module, inputs: calls.append(len(inputs[0])))
        trainer = learning.MAPPO(policy, current)
        losses, _ = trainer.ppo_update(batch)
        hook.remove()
        assert calls == [2, 2, 1]
        assert all(np.isfinite(value) for value in losses.values())
        assert all(torch.isfinite(p.grad).all() for p in policy.critic.parameters() if p.grad is not None)
        settings = builder.settings._replace(scheduling=replace(
            builder.settings.scheduling, arrival_slots=3,
        ))
        simulator = Simulator(settings)
        collector_builder = FeatureBuilder(settings, ERS(simulator.router, settings), args.user_info)
        run.worker_state = simulator, collector_builder, policy, current
        actor_state = ((run.numpy_state(policy.flight_actor), run.numpy_state(policy.placement_actor))
                       if policy.joint else run.numpy_state(policy.actor))
        with patch.object(run, "process_memory", learning.process_memory):
            episode = run.collect_episode((10, 0, actor_state, run.numpy_state(policy.critic), False))
        assert len(episode["samples"]) == 3 and episode["metrics"].invalid == 0
        first = episode["samples"][0]
        start = Simulator(settings).reset(10, 0)
        np.testing.assert_array_equal(first["global_graph"].uav_features[:, :2],
                                      (start.uav_positions[:, :2] / builder.scales.position).astype(np.float32))
        assert first["global_stats"][4] == 1.0
        assert episode["samples"][-1]["global_stats"][4] == np.float32(1 / 3)
        results.append(dict(flight=flight, placement=placement, chunks=calls,
                            collected_slots=3, invalid_placements=0, passed=True))
    return results


def main():
    """关闭本地 KaHyPar 调用，输出五项检查的真实数值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path,
                        default=ROOT / "output/checks/critic/reference")
    options = parser.parse_args()
    torch.set_num_threads(1)
    with (ROOT / "config/methods/mappo.toml").open("rb") as stream:
        args = checkpoint_args(tomllib.load(stream))
    args.hypergraph["hyperedges"]["partition"] = False
    args.critic, args.critic_chunk_size = "hgnn", 2
    args.flight, args.placement, args.placement_actor = "follow", "actor", "hgnn"
    args.placement_chunk_size, args.num_mini_batch = 128, 1
    settings = load_settings(ROOT / "config")
    simulator = Simulator(settings)
    builder = FeatureBuilder(settings, ERS(simulator.router, settings), args.user_info)
    snapshots = make_snapshots(settings)
    torch.manual_seed(17)
    policy = Policy(builder, args)
    batch, _ = make_batch(policy, args, builder, snapshots)
    memory = local_memory if os.name == "nt" else learning.process_memory
    with patch.object(learning, "process_memory", memory):
        report = dict(readout=check_readout(policy, builder, args, snapshots),
                      chunks=check_chunks(policy, args, batch),
                      modes=check_modes(args, builder, snapshots),
                      mlp=check_mlp(args, builder, snapshots, options.reference_root))
    report.update(passed=True, kahypar=False, reference_root=str(options.reference_root))
    output = ROOT / "output/checks/critic"
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("CRITIC_PASS", flush=True)


if __name__ == "__main__":
    main()

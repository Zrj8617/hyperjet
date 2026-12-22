"""核对异构放置 Actor、整图梯度累积与原 MLP 路径。"""

import copy
from dataclasses import replace
import importlib.util
import json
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
from experiments_v2.runs.train import build_graph_inputs, load_args
from methods_v2.ers import ERS, sort_placements
from methods_v2.hypergraph.graph import GraphBuilder
from methods_v2.hypergraph.hgnn import HypergraphEncoder, batch_graphs
from methods_v2.hypergraph.types import HyperedgeType as Edge, MemberRole as Role
from methods_v2.learning.mappo import MAPPO
from methods_v2.mappo.buffer import PlacementRolloutBuffer, JointRolloutBuffer
from methods_v2.mappo.features import FeatureBuilder
from methods_v2.mappo.policy import Policy, checkpoint_args


def load_reference(name, path):
    """从本次修改前的服务器副本加载数值比较对象。"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_actor(policy):
    """返回当前放置 Actor。"""
    return policy.placement_actor if policy.joint else policy.actor


def make_batch(policy, args, builder, graph_builder, snapshot):
    """用真实快照及空任务快照生成 minibatch，检查采样顺序映射。"""
    samples, values = [], []
    generator = torch.Generator().manual_seed(731)
    for state in (snapshot, replace(snapshot, new_dags=[], candidates={}), snapshot):
        features = builder.build(state)
        inputs = build_graph_inputs(state, features, graph_builder) if args.placement_actor == "hgnn" else None
        if inputs is not None:
            assert len(inputs["local_graphs"]) == len(np.unique(features.owners))
            if not features.keys:
                assert inputs == dict(local_graphs=[], slot_task_indices=[], candidate_nodes=[])
            else:
                assert sorted(np.concatenate(inputs["slot_task_indices"]).tolist()) == list(range(len(features.keys)))
                for graph, indices, candidates in zip(inputs["local_graphs"], inputs["slot_task_indices"],
                                                       inputs["candidate_nodes"]):
                    assert [features.keys[i] for i in indices] == graph.task_keys
                    for row, i in enumerate(indices):
                        assert all(candidates[row, j] >= 0 for j in np.flatnonzero(features.available_actions[i]))
        action, sample, value = policy.act(features, generator, graph_inputs=inputs)
        placements = action[1] if policy.joint else action
        expected = [(key, None if a == 0 else int(a - 1))
                    for key, a in zip(features.keys, sample["placements"].ravel())]
        assert placements == sort_placements(expected, features.ranks)
        samples.append(sample)
        values.append(value)
    buffer_class = JointRolloutBuffer if policy.joint else PlacementRolloutBuffer
    buffer = buffer_class(args)
    buffer.samples = samples
    buffer.value_preds = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    buffer.returns = buffer.value_preds + 0.2
    advantages = np.array([[0.8], [-0.2], [-0.6]], dtype=np.float32)
    batch = next(buffer.feed_forward_generator(advantages, np.random.default_rng(73)))
    if args.placement_actor == "hgnn":
        assert len(batch["placement_chunks"]) > 1
        expected_log_probs = batch["placement_log_probs"] if policy.joint else batch["log_probs"]
        logs = []
        for gs, ge, ts, te in batch["placement_chunks"]:
            assert ge > gs
            assert sum(len(g.task_keys) for g in batch["local_graphs"][gs:ge]) == te - ts
            with torch.no_grad():
                log_probs, _ = policy.evaluate_placement_chunk(batch, ts, te, gs, ge)
            logs.append(log_probs)
        torch.testing.assert_close(torch.cat(logs), expected_log_probs, atol=1e-6, rtol=1e-5)
    return batch, samples


def check_encoder(graph):
    """检查 DAG 方向、角色开关、零边以及逐图和拼图的一致性。"""
    torch.manual_seed(91)
    encoder = HypergraphEncoder(5, 3, 8)
    batch, _ = batch_graphs([graph])
    output = encoder(batch)
    swapped = copy.deepcopy(batch)
    roles = swapped["incidence_roles"]
    parent, child = roles == Role.PARENT_TASK, roles == Role.CHILD_TASK
    roles[parent], roles[child] = Role.CHILD_TASK, Role.PARENT_TASK
    difference = (output - encoder(swapped)).abs().max().item()
    assert difference > 1e-5
    encoder.use_role_embedding = False
    role_difference = (output - encoder(batch)).abs().max().item()
    assert role_difference > 1e-5
    encoder(batch).square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in encoder.parameters() if p.grad is not None)
    encoder.use_role_embedding = True
    combined, offsets = batch_graphs([graph, graph])
    joined = encoder(combined)
    torch.testing.assert_close(joined[:graph.num_nodes], output)
    torch.testing.assert_close(joined[offsets[1]:], output)
    no_edges = copy.deepcopy(batch)
    for name in ("edge_types", "incidence_nodes", "incidence_edges", "incidence_roles"):
        no_edges[name] = no_edges[name][:0]
    empty_output = encoder(no_edges)
    encoder.zero_grad()
    empty_output.sum().backward()
    assert torch.isfinite(empty_output).all()
    return dict(direction_difference=difference, role_difference=role_difference,
                batching=True, zero_edges=True)


def check_switches(snapshot, builder, graph_builder, args):
    """逐项关闭超边及角色嵌入，确认真实图可前向与反传。"""
    original = graph_builder.edges
    cases = [dict(original, **{key: False}) for key in original] + [{key: False for key in original}]
    result = []
    for switches in cases:
        graph_builder.edges = switches
        features = builder.build(snapshot)
        inputs = build_graph_inputs(snapshot, features, graph_builder)
        for enabled in (True, False):
            current = copy.deepcopy(args)
            current.hypergraph["use_role_embedding"] = enabled
            policy = Policy(builder, current)
            order = np.concatenate(inputs["slot_task_indices"])
            actor = get_actor(policy)
            candidates = torch.from_numpy(np.concatenate(inputs["candidate_nodes"]))
            assert (candidates == -1).any()
            captured = []
            hook = actor.scorer.register_forward_pre_hook(lambda module, values: captured.append(values[0]))
            distribution = actor(inputs["local_graphs"], candidates,
                                 torch.from_numpy(features.task_features[order, :, 8:]),
                                 torch.from_numpy(features.available_actions[order]))
            hook.remove()
            assert torch.count_nonzero(captured[0][:, :, 64:128][candidates == -1]) == 0
            loss = -distribution.log_probs(distribution.mode()).mean() - distribution.entropy().mean() * 0.01
            loss.backward()
            assert torch.isfinite(loss)
            assert all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None)
        result.append(dict(switches=switches, passed=True))
    graph_builder.edges = original
    return result


def accumulate(policy, batch, chunks, args):
    """按全批任务分母累计 PPO 损失与梯度。"""
    get_actor(policy).zero_grad()
    total = len(batch["placements"])
    old = batch["placement_log_probs"] if policy.joint else batch["log_probs"]
    advantages = batch["placement_advantages"] if policy.joint else batch["advantages"]
    policy_loss = entropy = 0.0
    for gs, ge, start, end in chunks:
        log_probs, entropies = policy.evaluate_placement_chunk(batch, start, end, gs, ge)
        ratios = (log_probs - old[start:end]).exp()
        loss = -torch.minimum(ratios * advantages[start:end],
                              ratios.clamp(1 - args.clip_param, 1 + args.clip_param)
                              * advantages[start:end]).sum() / total
        ent = entropies.sum() / total
        (loss - args.entropy_coef * ent).backward()
        policy_loss += loss.item()
        entropy += ent.item()
    gradients = {n: p.grad.clone() for n, p in get_actor(policy).named_parameters() if p.grad is not None}
    return policy_loss, entropy, gradients


def check_gradients(policy, batch, args):
    """比较整图多块和整批反传，并核对真实 PPO 更新器。"""
    total = len(batch["placements"])
    whole = [(0, len(batch["local_graphs"]), 0, total)]
    part = accumulate(policy, batch, batch["placement_chunks"], args)
    full = accumulate(policy, batch, whole, args)
    assert part[2].keys() == full[2].keys()
    error = max((part[2][name] - full[2][name]).abs().max().item() for name in part[2])
    for name in part[2]:
        torch.testing.assert_close(part[2][name], full[2][name], atol=1e-6, rtol=1e-4)
    assert abs(part[0] - full[0]) < 1e-6
    assert abs(part[1] - full[1]) < 1e-6
    first, second = copy.deepcopy(policy), copy.deepcopy(policy)
    trainer_a, trainer_b = MAPPO(first, args), MAPPO(second, args)
    whole_batch = dict(batch, placement_chunks=whole)
    a, _ = trainer_a.ppo_update(batch)
    b, _ = trainer_b.ppo_update(whole_batch)
    name = "placement_policy_loss" if policy.joint else "policy_loss"
    ent_name = "placement_entropy" if policy.joint else "entropy"
    assert abs(a[name] - b[name]) < 1e-6 and abs(a[ent_name] - b[ent_name]) < 1e-6
    for pa, pb in zip(get_actor(first).parameters(), get_actor(second).parameters()):
        if pa.grad is not None:
            torch.testing.assert_close(pa.grad, pb.grad, atol=1e-6, rtol=1e-4)
    return dict(total_tasks=total, chunks=len(batch["placement_chunks"]),
                gradient_max_error=error, policy_loss=full[0], entropy=full[1],
                policy_loss_error=abs(part[0] - full[0]), entropy_error=abs(part[1] - full[1]),
                ppo_update=True)


def check_mlp(builder, graph_builder, snapshot, args, output):
    """逐项比较修改前后 MLP 初始化、采样、打包和更新结果。"""
    reference = output / "reference"
    old_policy = load_reference("placement_reference_policy", reference / "methods_v2/mappo/policy.py")
    old_buffer = load_reference("placement_reference_buffer", reference / "methods_v2/mappo/buffer.py")
    old_learning = load_reference("methods_v2.learning.placement_reference", reference / "methods_v2/learning/mappo.py")
    report = []
    for flight in ("follow", "actor"):
        current = copy.deepcopy(args)
        current.flight, current.placement_actor = flight, "mlp"
        torch.manual_seed(741)
        policy = Policy(builder, current)
        torch.manual_seed(741)
        previous = old_policy.Policy(builder, current)
        for left, right in zip(get_actor(policy).parameters(), get_actor(previous).parameters()):
            assert torch.equal(left, right)
        _, samples = make_batch(policy, current, builder, graph_builder, snapshot)
        features = builder.build(snapshot)
        a = policy.act(features, torch.Generator().manual_seed(24))
        b = previous.act(features, torch.Generator().manual_seed(24))
        for key in a[1]:
            assert np.array_equal(a[1][key], b[1][key]), key
        assert a[2] == b[2]
        previous_buffer = (old_buffer.JointRolloutBuffer if policy.joint
                           else old_buffer.PlacementRolloutBuffer)(current)
        previous_buffer.samples = samples
        previous_buffer.value_preds = np.zeros((3, 1), dtype=np.float32)
        previous_buffer.returns = np.ones((3, 1), dtype=np.float32)
        current_buffer = (JointRolloutBuffer if policy.joint else PlacementRolloutBuffer)(current)
        current_buffer.samples = samples
        current_buffer.value_preds = previous_buffer.value_preds
        current_buffer.returns = previous_buffer.returns
        advantages = np.array([[0.8], [-0.2], [-0.6]], dtype=np.float32)
        old_batch = next(previous_buffer.feed_forward_generator(advantages, np.random.default_rng(5)))
        current_batch = next(current_buffer.feed_forward_generator(advantages, np.random.default_rng(5)))
        assert old_batch.keys() == current_batch.keys()
        assert all(torch.equal(old_batch[k], current_batch[k]) for k in old_batch)
        trainer = MAPPO(policy, current)
        previous_trainer = old_learning.MAPPO(previous, current)
        losses, _ = trainer.ppo_update(current_batch)
        previous_losses, _ = previous_trainer.ppo_update(old_batch)
        assert losses == previous_losses
        for left, right in zip(get_actor(policy).parameters(), get_actor(previous).parameters()):
            assert torch.equal(left, right)
        for left, right in zip(policy.critic.parameters(), previous.critic.parameters()):
            assert torch.equal(left, right)
        report.append(dict(flight=flight, exact_equal=True))
    assert checkpoint_args({}).placement_actor == "mlp"
    from argparse import Namespace
    options = Namespace(resume=None, method_config=ROOT / "config/methods/mappo.toml",
                        seed=None, flight_actor=None, user_info=None, flight=None, gamma=None,
                        placement=None, placement_actor="mlp", episodes_per_update=None,
                        rollout_workers=None, placement_chunk_size=None)
    loaded, _ = load_args(options)
    assert loaded.placement_actor == "mlp"
    return report


def main():
    """在服务器保存专项检查的真实数值。"""
    torch.set_num_threads(1)
    with (ROOT / "config/methods/mappo.toml").open("rb") as file:
        args = checkpoint_args(tomllib.load(file))
    args.flight, args.placement, args.placement_actor = "follow", "actor", "hgnn"
    args.placement_chunk_size = 16
    args.num_mini_batch = 1
    settings = load_settings(ROOT / "config")
    simulator = Simulator(settings)
    snapshot = simulator.reset(1, 0)
    builder = FeatureBuilder(settings, ERS(simulator.router, settings), args.user_info)
    graph_builder = GraphBuilder(settings, builder.ers, args.hypergraph)
    inputs = build_graph_inputs(snapshot, builder.build(snapshot), graph_builder)
    report = dict(encoder=check_encoder(inputs["local_graphs"][0]),
                  switches=check_switches(snapshot, builder, graph_builder, args))
    report["gradients"] = []
    for flight in ("follow", "actor"):
        args.flight = flight
        torch.manual_seed(19)
        policy = Policy(builder, args)
        batch, _ = make_batch(policy, args, builder, graph_builder, snapshot)
        report["gradients"].append(dict(flight=flight, **check_gradients(policy, batch, args)))
    output = ROOT / "output/checks/placement"
    report["mlp"] = check_mlp(builder, graph_builder, snapshot, args, output)
    report["passed"] = True
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("PLACEMENT_PASS", flush=True)


if __name__ == "__main__":
    main()

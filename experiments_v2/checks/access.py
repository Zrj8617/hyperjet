"""用固定策略核对改派观测、两头动作、回合账本及样本回读，全程不更新。"""

from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from numpy.testing import assert_allclose as close, assert_array_equal as equal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from environment_v2.contracts import DataView, TaskView
from environment_v2.communication.routing import Hop, LinkType
from environment_v2.entities.uav import UAV
from environment_v2.settings import load_settings
from environment_v2.simulator import Simulator
from environment_v2.types import TaskStatus
from experiments_v2.checks import simulator, slot_runtime
from experiments_v2.checks.slot_runtime import make_dag
from experiments_v2.runs import online, train, worker
from methods_v2.mappo.buffer import JointRolloutBuffer, pack_joint_samples
from methods_v2.mappo.policy import radial_action, log_jacobian
from methods_v2.mappo.reward import compute_reward_terms


def check_fields(env):
    """核对两种质心、唯一交付缺口、旧任务归属和不可见原机。"""
    s = replace(env.snapshot, slot=1, new_dags=[], candidates={})
    s.uav_positions[0, :2] = 400
    s.ue_positions[:2, :2] = [[300, 400], [500, 400]]
    s.coverage[:] = False
    s.coverage[:2, 0] = True
    s.manager_uav[:2] = 0
    s.uav_adjacency[:] = False
    build = env.builder.build
    up = Hop(0, 0, LinkType.GROUND_TO_AIR)
    down = Hop(0, 0, LinkType.AIR_TO_GROUND)
    second = env.ers.router.transfer_duration_s(up, 1, s.ue_positions, s.uav_positions)
    for calc, tx in [([.05, .15], [.05, .15]), ([.15, .05], [.15, .05]),
                     ([.1, .3], [0., 0.]), ([0., 0.], [.1, .3])]:
        dags = [make_dag(i, 1, 5, [t * 5e9], ue=i) for i, t in enumerate(calc) if t]
        s.ue_tx_backlog_bits[:2] = np.array(tx) / second
        f = build(replace(s, new_dags=dags, candidates={d.id: (None, 0) for d in dags}))
        close(f.weights[:2, :2].T, [calc, tx])
        close(f.observations[0, [23, 24, 57, 58]], [0, 0, (-50 if tx[0] == .15 else 50) / 415, 0])
        print("centroid", f.weights[:2].tolist(), f.observations[0, [23, 57]])
    s.ue_tx_backlog_bits[:] = 0
    s.coverage[1, 0] = False
    f = build(s)
    close(f.observations[0, [23, 57]], [-100 / 415, 0])
    equal(f.observations[1, 22:29], 0)
    equal(f.observations[1, 57:], 0)
    dag = make_dag(9, 0, 4, [1e8], outputs=[2e6])
    old = replace(s, old_dags=(dag,), candidates={9: (None, 0)},
                  tasks={(9, 0): TaskView(1, TaskStatus.FINISHED, 0, 0)})
    relay = Hop(1, 0, LinkType.AIR_TO_AIR)
    for path, sender, missing in [((), 1, 2.), (((relay, 1e5), (down, 2e6)), 1, 2.),
                                  (((down, 4e5),), 0, .4)]:
        data = DataView((1, 0) if sender == 0 else (1,), {None: path})
        f = build(replace(old, data={(9, "return", 0): data}))
        assert not f.keys and f.weights[0, 0] == 0
        close(f.observations[0, [47, 51, 53, 54, 55, 56]], [3, 0, missing, 1/60, 0, 0])
        close(f.observations[:, 52].sum(), missing)
        close(f.observations[sender, 52], missing)
        close(f.weights[0, 2], env.ers.router.transfer_duration_s(
            down, missing * 1e6, s.ue_positions, s.uav_positions))
        print("return", sender, missing, f.weights[0])
    dag = make_dag(9, 0, 4, [1e8] * 4, edges=[(0, 2), (1, 2)], inputs=[0, 0, 0, 2e6])
    tasks = {(9, 0): TaskView(0, TaskStatus.RUNNING, .01, 5e7),
             (9, 1): TaskView(None, TaskStatus.FINISHED, 0, 0),
             (9, 2): TaskView(None, TaskStatus.WAITING_DATA, 0, 1e8),
             (9, 3): TaskView(1, TaskStatus.WAITING_DATA, 0, 1e8)}
    s.ue_tx_backlog_bits[0] = 1e6
    s.ue_cpu_backlog_s[0] = .25
    data = {(9, "input", 3): DataView((None,), {1: ((up, 1e6), (Hop(0, 1, LinkType.AIR_TO_AIR), 2e6))}),
            (9, "predecessor", 1): DataView((None,), {})}
    case = replace(old, tasks=tasks, data=data, old_dags=(dag,),
                   new_dags=[make_dag(10, 1, 6, [1e8])], candidates={9: (None, 0), 10: (None, 0)})
    f = build(case)
    assert f.keys == [(10, 0), (9, 2), (9, 3)]
    close(f.weights[0], [.06, second * 1e6, 0])
    close(f.observations[0, [50, 51, 53, 55, 56]], [1/480, .5, 0, .25, 1])
    equal(f.available_actions[:, 2], [False, False, True])
    equal(f.task_features[2, 2, 19:], [0, 0, 0, 0, 0, 1, 0, -1])
    equal(f.task_features[1, :2, 26], [-1, -1])
    close(f.task_features[2, 1, 19], second * 1e6)
    equal(f.task_features[0, :2, 13:15], [[1, 0], [0, 1]])
    close(f.task_features[1, 0, 8:13], [2/3, 0, 1/3, .8, .6])
    case.uav_cpu_backlog_s[1], case.uav_tx_backlog_bits[1] = 21., 43e6
    changed = build(case)
    equal(changed.observations[0], f.observations[0])
    equal(changed.task_features, f.task_features)
    assert changed.ranks == f.ranks and changed.observations[1, 32] == 21
    assert not build(replace(case, candidates={})).keys
    tasks[9, 0] = TaskView(0, TaskStatus.FINISHED, 0, 0)
    data[9, "predecessor", 0] = DataView((0, None), {})
    tasks[9, 2] = TaskView(None, TaskStatus.QUEUED_COMPUTE, 0, 1e8)
    case.ue_cpu_backlog_s[0] += .5
    ready = build(case)
    close(ready.observations[0, [50, 51, 55]], [0, 0, .75])
    assert ready.task_features[1, 0, 26] == 1
    print("old", f.keys, f.observations[0, 42:], ready.observations[0, 42:])


def check_boundary(settings, args):
    """让环境和 online 执行相同末三步，核对回传、超时和未决。"""
    sim, env = Simulator(settings), worker.Environment(settings, args)
    sim.reset(7, 1)
    env.reset(7, 1)
    for instance in (sim, env.env):
        simulator.inject_boundary(instance)
        instance.runtime.advance(197.)
        instance.runtime.refresh_positions(instance.ue.positions, instance.uav.positions)
        instance.snapshot = instance._make_snapshot(197)
    env.snapshot = env.env.snapshot
    for i in range(197, 200):
        s = sim.snapshot
        action = np.zeros((5, 2)), [((d.id, 0), d.id if d.id < 2 else None)
                                    for d in s.new_dags if d.id in s.candidates]
        equal(env.build_frame()["features"].state, env.builder.build(s).state)
        r, following = sim.step(*action)
        terms = compute_reward_terms(r, 1, 19.5, snapshot=s, reward_mode="v1")
        out = env.step(action)
        assert out["reward"] == terms.total and out["done"] == r.done == (i == 199)
    assert following is out["frame"] is None and r.active_ids == (2,)
    assert r.completed_dags[0].finish_time_s == r.timed_out_dags[0].settled_time_s == 200
    assert terms.active_s == 3 and terms.completion_reward == 1 and terms.timeout_reward == 0
    print("terminal", r.completed_dags, r.timed_out_dags, r.active_ids, terms)
    early = replace(r, completed_dags=(replace(r.completed_dags[0], finish_time_s=199.25),))
    assert compute_reward_terms(early, 1, 19.5, snapshot=s, reward_mode="v1").active_s == 2.25
    with np.testing.assert_raises(ValueError):
        compute_reward_terms(replace(r, invalid_placements=1), 1, 19.5, snapshot=s, reward_mode="v1")
    z = torch.tensor([[0., 0.], [5., 0.], [3., 4.], [0., -1000.], [1e-12, 0.]], dtype=torch.double)
    u = radial_action(z).numpy()
    close(np.linalg.norm(u, axis=1), np.tanh([0, 5, 5, 1000, 1e-12]))
    close(log_jacobian(z)[:3], [0, *([np.log(np.tanh(5)/5/np.cosh(5)**2)] * 2)], atol=1e-14)
    assert torch.isfinite(log_jacobian(z)).all()
    fleet = UAV(np.tile([797., 400., 100.], (5, 1)))
    flights = fleet.apply_flight_actions(np.array([[.3, .4], [.6, .8], *u[:3]]), settings.uav, settings.region)
    close(fleet.positions[:2, :2], [[800, 404]] * 2)
    close([x.excess_m for x in flights[:2]], [2.5, 10])
    b = compute_reward_terms(replace(r, flights=flights[:2]), 1, 19.5, snapshot=s, reward_mode="v1")
    close(b.boundary_reward, -.125)
    print("radial", u.tolist(), log_jacobian(z).tolist(), flights[:2])
    fleet.positions[:, 0] = 800.
    for speed in (0., 1.):
        moves = fleet.apply_flight_actions(np.array([[speed, 0.]] + [[0., 0.]]*4),
                                           settings.uav, settings.region)
        equal(moves[0].actual_mps, [0., 0.])
        test = replace(r, flights=moves, flight_energy_j=sum(x.energy_j for x in moves))
        value = compute_reward_terms(test, 1, 19.5, snapshot=s, reward_mode="v1").total
        print("edge", speed, moves[0], value)
        if not speed:
            hover = value
        else:
            close(value - hover, -.15 - (moves[0].energy_j - 160)/8000)


def check_batch(policy, samples, batch=None):
    """混合不等长样本，逐条比对动作、观测、索引和行为概率。"""
    if batch is None:
        batch = pack_joint_samples(samples)
    equal(batch["task_counts"], [len(s["keys"]) for s in samples])
    equal(batch["owners"], np.concatenate([s["owners"] + 5*i for i, s in enumerate(samples)]))
    for name in ("observations", "keys", "available_actions", "task_features", "placements",
                 "flight", "flight_log_probs", "placement_log_probs", "command", "landing"):
        equal(batch[name], np.concatenate([s[name] for s in samples]))
    equal(batch["states"], np.stack([s["state"] for s in samples]))
    equal(batch["dones"].flatten(), [s["done"] for s in samples])
    v, flight, entropy, placement, entropies = policy.evaluate_actions(batch)
    assert torch.isfinite(entropy) and torch.isfinite(entropies).all()
    errors = [float(torch.max(abs(v - batch["values"])))]
    for log, key in [(flight, "flight_log_probs"), (placement, "placement_log_probs")]:
        errors.append(float(torch.max(abs((log - batch[key]).exp() - 1))) if log.numel() else 0.)
    assert max(errors) < 1e-5, errors
    return errors


def check_actions(runner):
    """检查确定性动作、空动作、一次编码及非法槽概率。"""
    policy = runner.sampler
    env = runner.environments[0]
    f = runner.frames[0]["features"]
    calls = []
    hook = policy.actor.base.register_forward_hook(lambda m, x, y: calls.append(tuple(y.shape)))
    action, sample, _ = policy.act(f, None, deterministic=True)
    hook.remove()
    assert len(calls) == 1 and calls[0][0] == 5
    flight, dist = policy.actor(*(torch.from_numpy(x) for x in (
        f.observations, f.task_features, f.owners, f.available_actions)))
    equal(sample["flight"], flight.mean)
    equal(action[0], radial_action(flight.mean.double()))
    equal(sample["placements"], dist.mode())
    assert not dist.probs[~f.available_actions].any()
    zero = replace(env.snapshot, new_dags=[], candidates={})
    empty = env.builder.build(zero)
    (command, placements), blank, _ = policy.act(empty, torch.Generator())
    assert command.shape == (5, 2) and not placements and empty.task_features.shape == (0, 6, 27)
    fleet = UAV(zero.uav_positions.copy())
    fleet.apply_flight_actions(command, env.settings.uav, env.settings.region)
    blank.update(landing=fleet.positions[:, :2], done=False)
    print("deterministic", calls, "K", len(f.keys), "masked", int((~f.available_actions).sum()),
          "K0 errors", check_batch(policy, [blank]))
    return blank


def get_weights(s, f):
    """沿用训练记录口径，并检查特征中的加权质心。"""
    from experiments_v2.runs.metrics import get_weights as measure_weights
    return measure_weights(s, f, verify=True)


def summarize_weights(rows):
    """按有无需求分组，保留占比和距离的均值及分位数。"""
    summary = dict(counts=Counter(r["group"] for r in rows))
    for key in ("calc_share", "comm_share", "shift_m"):
        x = [r[key] for r in rows if r["group"] == "both"]
        if x:
            summary[key] = dict(mean=np.mean(x), p0_10_50_90_100=np.percentile(x, [0, 10, 50, 90, 100]).tolist())
    return summary


def check_episode(runner, args, short, reference, path):
    """通过整回合生产入口逐步比对外生场景、交付、活跃时间和 online 样本。"""
    train.initialize_worker(runner.settings, args)
    sim, builder, policy, _ = train.worker_state
    offers, settled, weights, speeds = {}, {}, [], []
    totals = Counter()
    deadlines, delivered, history, actual = {}, set(), [], []
    mode = args.observation_mode
    start = perf_counter()

    def observe(s, f, action, sample, r, terms, following):
        t = s.slot
        external = (sim.region.centers.tolist(), s.ue_positions.tolist(),
                    [simulator.describe_dag(d) + [d.deadline_time_s] for d in s.new_dags])
        if mode == "raw":
            reference.append(external)
        else:
            assert external == reference[t]
        keys = {(i, j) for i, tasks in s.decisions.items() for j in tasks}
        k = len(keys)
        assert len(f.keys) == k and set(f.keys) == keys == set(f.ranks)
        assert f.observations.shape == (5, 59) and f.task_features.shape == (k, 6, 27)
        assert f.available_actions.shape == (k, 6) and f.state.shape == (317,)
        assert np.isfinite(f.state).all() and np.isfinite(f.task_features).all()
        equal(f.state[:295], f.observations.ravel())
        close(f.state[[295, 296, 297, 314, 315, 316]],
              [len(s.new_dags)/60, sum(d.id not in s.candidates for d in s.new_dags)/60,
               sum(d.cpu_cycles.sum() for d in s.new_dags)/25e9, (200-t)/200, len(s.old_dags)/60, k/480])
        close(f.state[298:314], np.bincount((s.ue_positions[:, :2]//200).astype(int).clip(0, 3)
                                          @ [4, 1], minlength=16)/60)
        flight, placements = action
        assert [key for key, node in placements] == sorted(keys, key=lambda key: (-f.ranks[key], key))
        owners = {d.id: s.manager_uav[d.ue_id] for d in (*s.new_dags, *s.old_dags)}
        for i, key in enumerate(f.keys):
            assert f.owners[i] == owners[key[0]]
            assert set(np.flatnonzero(f.available_actions[i])) == {0 if u is None else u+1 for u in s.choices(key)}
        for key, node in placements:
            if key in s.tasks:
                totals["keep" if node == s.tasks[key].device else "move"] += 1
        assert not r.invalid_placements and r.done == (t == 199) == (following is None)
        if t < 3:
            other, result = short[t]
            for name in sample:
                equal(sample[name], other[name])
            assert terms.total == result["reward"] and result["done"] == r.done
            equal(result["frame"]["features"].state, builder.build(following).state)
        for d in r.offers:
            assert d.dag_id not in offers
            offers[d.dag_id] = d.arrival_time_s
            deadlines[d.dag_id] = d.deadline_time_s
        delivered.update(d.dag_id for d in r.completed_dags)
        for d in r.timed_out_dags:
            assert d.settled_time_s == deadlines[d.dag_id]
        ends = {d.dag_id: d.settled_time_s for d in (*r.completed_dags, *r.timed_out_dags)}
        assert not settled.keys() & ends.keys()
        settled.update(ends)
        assert offers.keys() - settled.keys() == set(r.active_ids)
        active = sum(ends.get(d.id, t+1) - max(t, d.arrival_time_s) for d in (*s.old_dags, *s.new_dags))
        excess = sum(x.excess_m for x in r.flights)
        energy = [r.ue_tx_energy_j, r.tx_energy_j, r.return_energy_j]
        expected = [len(r.completed_dags), -active/20, -sum(x.energy_j for x in r.flights)/8000,
                    -sum(energy)/40, -excess/100]
        close([terms.completion_reward, terms.delay_reward, terms.energy_reward,
               terms.transmission_reward, terms.boundary_reward], expected, atol=1e-11)
        error = abs(terms.total - sum(expected))
        assert error < 1e-10
        totals["reward_max_error"] = max(totals["reward_max_error"], error)
        totals.update(active_s=active, completed=len(r.completed_dags), expired=len(r.timed_out_dags),
                      slots=1, ue_j=energy[0], uav_j=energy[1], return_j=energy[2], flight_j=r.flight_energy_j,
                      excess_m=excess, reward=terms.total)
        close(flight * 15, [x.command_mps for x in r.flights], atol=1e-12)
        close(sample["landing"], s.uav_positions[:, :2] + [x.actual_mps for x in r.flights])
        speeds.extend(np.linalg.norm(flight, axis=1))
        history.append(dict(**asdict(terms), total=terms.total))
        actual.extend(np.linalg.norm([x.actual_mps for x in r.flights], axis=1))
        if t in (0, 1, 199):
            np.savez(path / f"{mode}_{t}.npz", **sample)
        rows = get_weights(s, f)
        weights.extend(rows)
        stream.write(json.dumps(dict(slot=t, k=k, old=len(s.old_dags), arrivals=len(r.offers), ends=ends,
                                     pending=r.active_ids, terms=asdict(terms), total=terms.total, error=error,
                                     energy=energy, excess=excess, q019=rows, z=sample["flight"].tolist(),
                                     command=flight.tolist(), landing=sample["landing"].tolist())) + "\n")
        if t == 4:
            print("Q019 first5", mode, json.dumps(summarize_weights(weights)))
        if t in (0, 4) or (t+1) % 25 == 0:
            stream.flush()
            print(mode, "slots", t+1, "elapsed", round(perf_counter()-start, 3), "K", k, "arrivals", len(offers))

    with (path / f"{mode}.jsonl").open("w", encoding="utf-8") as stream:
        result = train.collect_episode((runner.env_seeds[0], runner.local_episodes[0],
                                        train.numpy_state(runner.policy.actor),
                                        train.numpy_state(runner.policy.critic), False), observe)
    for name in runner.modules:
        for key, value in getattr(policy, name).state_dict().items():
            assert torch.equal(value, getattr(runner.policy, name).state_dict()[key])
    buf = JointRolloutBuffer(args)
    buf.add_episode(result["samples"], result["rewards"], result["values"])
    buf.compute_returns(runner.trainer.value_normalizer)
    close(buf.returns[-1, 0], result["rewards"][-1], atol=1e-5)
    errors = np.max([check_batch(policy, buf.samples[i:i+10]) for i in range(0, 200, 10)], axis=0)
    pending = offers.keys() - settled.keys()
    assert len(buf.samples) == totals["slots"] == 200
    assert len(offers) == totals["completed"] + totals["expired"] + len(pending)
    durations = [sum(settled[i]-offers[i] for i in delivered),
                 sum(deadlines[i]-offers[i] for i in settled.keys()-delivered),
                 sum(200-offers[i] for i in pending)]
    integral = sum(durations)
    groups = [[], [], []]
    for i, arrival in offers.items():
        groups[np.searchsorted([11/3, 13/3], deadlines[i]-arrival, side="right")].append(i in delivered)
    ddl = [dict(arrivals=len(g), delivered=sum(g), rate=np.mean(g)) for g in groups]
    stats = {}
    for key in history[0]:
        values = [row[key] for row in history]
        stats[key] = dict(mean=np.mean(values), std=np.std(values), sum=np.sum(values).item())
    close(integral, totals["active_s"], rtol=1e-12)
    return dict(totals, arrivals=len(offers), pending=len(pending), integral=integral, durations=durations,
                ddl=ddl, statistics=stats, invalid=result["metrics"].invalid,
                speed_mps_p0_10_50_90_100=np.percentile([np.array(speeds)*15, actual],
                                                       [0, 10, 50, 90, 100], axis=1).tolist(),
                errors=errors.tolist(), last_reward=result["rewards"][-1], last_return=float(buf.returns[-1, 0]),
                speed99=int(np.count_nonzero(np.array(speeds) >= .99)), q019=summarize_weights(weights))


@torch.no_grad()
def main():
    """先做定向检查，再按相同外生样本各采一局。"""
    assert __debug__ and not torch.is_grad_enabled()
    path = Path(sys.argv[1])
    settings = load_settings(ROOT / "config")
    print("runtime", ROOT, sys.version, torch.__version__, np.__version__, __debug__, train.__file__)
    assert (settings.region.side_length_m, settings.channel.min_received_power_dbm) == (800, -80)
    print(settings)
    reference = []
    for mode in ("raw", "train"):
        args = online.build_args(device="cpu", observation_mode=mode, train_seed=7,
                                 num_envs=1, batch_size=1, sequence_length=3)
        options = SimpleNamespace(seed=7, device="cpu", method_config=ROOT/"config/methods/mappo.toml",
                                  observation_mode=mode, resume=None, flight_actor=None, user_info=None,
                                  flight=None, gamma=None, placement=None, placement_actor=None,
                                  episodes_per_update=None, rollout_workers=None, placement_chunk_size=None)
        episode_args, _ = train.load_args(options)
        print("configuration", mode, vars(episode_args), vars(args))
        for a in (args, episode_args):
            assert (a.flight, a.placement, a.user_info, a.critic, a.reward_mode, a.gamma,
                    a.observation_mode) == ("actor", "actor", "full", "mlp", "v1", .99, mode)
        runner = online.OnlineRunner(settings, args, lambda row: None, parallel=False, pool_dir=path / mode)
        try:
            if mode == "raw":
                check_fields(runner.environments[0])
                check_boundary(settings, args)
                fixture = slot_runtime.event_settings(settings)
                simulator.check_access(fixture)
                slot_runtime.check_withdrawal(fixture)
                slot_runtime.check_reuse(fixture)
            runner.reset_env(0)
            modules = [runner.policy.actor, runner.policy.critic, runner.sampler.actor,
                       runner.sampler.critic, runner.trainer.value_normalizer]
            before = [[v.clone() for v in m.state_dict().values()] for m in modules]
            optimizers = [getattr(runner.trainer, name) for name in runner.optimizers]
            params = [p for opt in optimizers for g in opt.param_groups for p in g["params"]]
            assert len(params) == len(set(params)) and set(params) == set(modules[0].parameters()) | set(modules[1].parameters())
            blank = check_actions(runner)
            short = []
            for _ in range(3):
                runner.step(learn=False)
                short.append((runner.last_samples[0], runner.last_results[0]))
            if mode == "raw":
                first = short[0][0]
            for key in ("observations", "task_features", "keys", "owners", "available_actions", "state"):
                equal(first[key], short[0][0][key])
            batch, _ = runner.buffer.sample(1, runner.rng, 0)
            equal(batch["episode"], [1, 1, 1])
            equal(batch["slot"], [0, 1, 2])
            samples = [sample for sample, _ in short]
            print("online", mode, batch["task_counts"], check_batch(runner.sampler, samples, batch),
                  "mixed", check_batch(runner.sampler, [samples[0], blank, samples[1]]))
            report = {}
            if sys.argv[2:] != ["--short"]:
                report = check_episode(runner, episode_args, short, reference, path)
            for module, saved in zip(modules, before):
                assert all(torch.equal(x, y) for x, y in zip(module.state_dict().values(), saved))
            assert runner.updates == 0 and all(not opt.state for opt in optimizers)
            report.update(mode=mode, seed=7, episode=1, env_seed=runner.env_seeds[0],
                          local_episode=runner.local_episodes[0], updates=runner.updates,
                          unchanged_tensors=list(map(len, before)),
                          parameters=[sum(p.numel() for p in m.parameters()) for m in modules[:2]],
                          adam_states=[len(opt.state) for opt in optimizers])
            print("PASS", json.dumps(report))
            (path / f"{mode}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        finally:
            runner.close()


if __name__ == "__main__":
    main()

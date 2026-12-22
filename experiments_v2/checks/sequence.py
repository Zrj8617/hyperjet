"""核对轨迹回放、GAE和逐步日志。"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def check_buffer():
    """用可追踪时隙核对容量、完整淘汰和抽样边界。"""
    import numpy as np
    from methods_v2.mappo.replay import ReplayBuffer

    args = SimpleNamespace(sequence_length=128, flight="actor", placement="heft", critic="mlp")
    buffer = ReplayBuffer(10000, args)

    def collect(first, last):
        for step in range(first, last):
            for env in range(5):
                episode, slot = step // 200 * 5 + env, step % 200
                value = episode * 1000 + slot
                state = np.array([value], dtype=np.float32)
                sample = dict(state=state, observations=state.reshape(1, 1),
                              flight=np.zeros((1, 2), np.float32), log_probs=state.reshape(1, 1) / 1000)
                done = slot == 199
                buffer.add(sample, -float(value), np.zeros_like(state) if done else state + 1,
                           done, step, step, env_id=env, episode=episode, slot=slot)

    class RecentEpisodes:
        """选末五条合格轨迹，分别探测起点的两个端点。"""

        def __init__(self, last):
            self.last = last

        def choice(self, count, size, replace):
            assert size == 5 and not replace
            return range(count - size, count)

        def integers(self, stop):
            return stop - 1 if self.last else 0

    collect(0, 200)
    assert buffer.slot_count == 1000 and list(buffer.episodes) == list(range(5))
    for last, start in ((False, 0), (True, 72)):
        batch, stats, segments = buffer.sample(5, RecentEpisodes(last), 200, 0)
        assert segments == [(episode, start) for episode in range(5)]
        assert stats["unique_sampled_slots"] == 640
        states = batch["states"].numpy().reshape(5, 128)
        assert np.array_equal(states % 1000, np.tile(np.arange(start, start + 128), (5, 1)))
        assert np.array_equal(batch["rewards"].numpy(), -batch["states"].numpy())
        done = batch["dones"].numpy().astype(bool)
        assert done.sum() == (5 if last else 0)
        assert np.array_equal(batch["next_states"].numpy(), np.where(done, 0, batch["states"].numpy() + 1))
        np.testing.assert_array_equal(batch["log_probs"].numpy(), batch["states"].numpy() / 1000)

    collect(200, 327)
    _, stats, segments = buffer.sample(5, RecentEpisodes(True), 327, 327)
    assert stats["valid_trajectories"] == 5 and {ep for ep, _ in segments} == set(range(5))
    collect(327, 328)
    batch, stats, segments = buffer.sample(5, RecentEpisodes(True), 328, 328)
    assert stats["valid_trajectories"] == 10 and segments == [(episode, 0) for episode in range(5, 10)]
    assert not batch["dones"].any()
    collect(328, 2000)
    assert buffer.slot_count == 10000 and buffer.retired_count == 0
    collect(2000, 2001)
    assert buffer.slot_count == 9805 and buffer.retired_count == 200
    assert list(buffer.episodes) == list(range(1, 55))
    assert buffer.retired_uses > 0
    assert sum(len(ep["records"]) for ep in buffer.episodes.values()) == buffer.slot_count
    assert sum(ep["bytes"] for ep in buffer.episodes.values()) == buffer.memory_bytes()
    _, stats, segments = buffer.sample(5, np.random.default_rng(1), 2001, 2001)
    assert len({episode for episode, _ in segments}) == 5
    assert all(start + 128 <= len(buffer.episodes[episode]["records"]) for episode, start in segments)
    return dict(stats, slots_at_capacity=10000, slots_after_eviction=9805,
                evicted_id=0, first_start=0, last_start=72, eligible_at_127=False, eligible_at_128=True)


def check_gae():
    """用展开求和独立核对GAE、终止掩码和非终止段末自举。"""
    import torch
    from methods_v2.learning.mappo import MAPPO
    errors = []
    for gamma in (0.5,0.99):
        for lam in (0.0,0.95):
            values = torch.tensor([[10.],[11.],[12.],[13.],[20.],[21.],[22.],[23.]])
            following = values+1
            rewards = torch.tensor([[-1.],[-2.],[-3.],[-4.],[-5.],[-6.],[-7.],[-8.]])
            dones = torch.tensor([[0.],[0.],[0.],[0.],[0.],[0.],[0.],[1.]])
            updates = []
            norm = SimpleNamespace(running_mean_var=lambda:(torch.zeros(1),torch.ones(1)),
                                   update=lambda targets:updates.append(targets.clone()))
            policy = SimpleNamespace(critic_mode="mlp",critic=lambda states:states,
                                     prepare_batch=lambda batch,size:None,flight="actor")
            trainer = SimpleNamespace(policy=policy,critic_chunk_size=512,device=torch.device("cpu"),
                                      value_normalizer=norm,args=SimpleNamespace(gamma=gamma,gae_lambda=lam,
                                      sequence_length=4,ppo_epoch=1),joint=False,_events=[],
                                      ppo_update=lambda batch:({"loss":0.0},None))
            batch = dict(states=values,next_states=following,rewards=rewards,dones=dones,
                         observations=torch.zeros(40,1),returns=torch.zeros(8,1),task_counts=torch.zeros(8,dtype=torch.long))
            MAPPO.train_replay(trainer,batch)
            residual = (rewards+gamma*(1-dones)*following-values).flatten().tolist()
            expected = []
            for start in (0,4):
                for index in range(start,start+4):
                    advantage = sum((gamma*lam)**(k-index)*residual[k] for k in range(index,start+4))
                    expected.append(advantage+values[index,0].item())
            error = float((trainer.replay_targets.flatten()-torch.tensor(expected)).abs().max())
            assert error < 1e-5
            assert len(updates)==1
            assert abs(trainer.replay_targets[3,0].item()-(-4+gamma*14)) < 1e-5
            assert trainer.replay_targets[-1,0].item()==-8
            errors.append(error)
    return dict(max_error=max(errors),cases=4)


def check_logs(metrics, steps, args, horizon, update_count, evaluations):
    """核对训练、评估日志及每回合的未折扣奖励。"""
    assert not any(row["kind"].endswith("_step") for row in metrics)
    groups = defaultdict(list)
    training = defaultdict(list)
    for row in steps:
        restored = (-row["delay_penalty"] - row["energy_penalty"] + row.get("completion_reward", 0.)
                    + row.get("timeout_reward", 0.) + row.get("task_reward", 0.))
        assert abs(row["reward"] - restored) < 1e-12
        assert row["train_seed"] == args.train_seed
        if row["kind"] == "train_step":
            assert row["seed"] == args.train_seed
            training[row["env_steps"]].append(row)
            groups["train", row["episode"]].append(row)
        else:
            assert row["seed"] == args.evaluation_seed
            groups["evaluation", row["update"], row["episode"]].append(row)
    warmup = horizon * args.num_envs
    total = warmup + update_count * args.num_envs
    assert list(training) == list(range(args.num_envs, total + 1, args.num_envs))
    for step, rows in training.items():
        assert {row["env_id"] for row in rows} == set(range(args.num_envs))
        assert {row["update"] for row in rows} == {max(0, (step - warmup) // args.num_envs - 1)}
    completed = 0
    reward_error = 0.
    for row in metrics:
        if row["kind"] == "train_episode":
            key = "train", row["episode"]
        elif row["kind"] == "evaluation_episode":
            key = "evaluation", row["update"], row["episode"]
        else:
            continue
        episode = groups[key]
        assert [slot["slot"] for slot in episode] == list(range(horizon))
        assert [slot["done"] for slot in episode] == [False] * (horizon - 1) + [True]
        reward_error = max(reward_error, abs(sum(slot["reward"] for slot in episode) - row["episode_return"]))
        assert reward_error < 1e-9
        completed += 1
    assert [(row["update"], row["env_steps"]) for row in metrics if row["kind"] == "evaluation"] == evaluations
    for update, env_steps in evaluations:
        for episode in range(args.evaluation_episodes):
            rows = groups["evaluation", update, episode]
            assert len(rows) == horizon and {row["env_steps"] for row in rows} == {env_steps}
    updates = [row for row in metrics if row["kind"] == "update"]
    assert [row["update"] for row in updates] == list(range(1, update_count + 1))
    assert [row["env_steps"] for row in updates] == list(range(warmup + args.num_envs, total + 1, args.num_envs))
    for row in updates:
        assert row["sequence_count"] == args.batch_size and row["sequence_length"] == args.sequence_length
        assert row["sampled_slots"] == row["unique_sampled_slots"] == args.batch_size * args.sequence_length
        assert row["buffer_slots"] == row["env_steps"]
    assert len(steps) == total + len(evaluations) * args.evaluation_episodes * horizon
    return dict(train_steps=total, step_rows=len(steps), updates=len(updates),
                evaluations=evaluations, completed_episodes=completed, reward_max_error=reward_error,
                update_mean_s=sum(row["elapsed_s"] for row in updates) / len(updates))


def check_run(output, device, name, overrides):
    """用默认回合长度和抽样规模跑预采样及3次真实更新。"""
    import numpy as np
    import torch
    from environment_v2.settings import load_settings
    from experiments_v2.runs.online import OnlineRunner, build_args

    settings = load_settings(ROOT / "config")
    args = build_args(device, flight="actor", placement="actor", train_seed=10, **overrides)
    horizon = settings.scheduling.episode_slots
    warmup = args.num_envs * horizon
    assert (args.num_envs, args.buffer_capacity, args.batch_size, args.sequence_length, horizon) == (5, 10000, 5, 128, 204)
    assert (args.evaluation_seed, args.evaluation_episodes, args.gamma, args.gae_lambda, args.ppo_epoch) == (1, 10, .99, .95, 1)
    rows = []
    runner = OnlineRunner(settings, args, rows.append)
    print("WORKERS", name, [process.pid for process in runner.processes], flush=True)
    try:
        modules = [getattr(runner.policy, key) for key in runner.modules]
        optimizers = [runner.trainer.flight_optimizer, runner.trainer.placement_optimizer, runner.trainer.critic_optimizer]
        norm = runner.trainer.value_normalizer

        def snapshot():
            return [value.detach().clone() for module in [*modules, norm] for value in module.state_dict().values()]

        def check_same(previous):
            assert all(torch.equal(a, b) for a, b in zip(previous, snapshot(), strict=True))

        snapshot_before = snapshot()
        start = perf_counter()

        def emit(row):
            rows.append(row)
            if row["kind"] == "prefill" and row["env_steps"] % 250 == 0:
                print("PREFILL", name, row["env_steps"], f"{perf_counter()-start:.1f}s", flush=True)

        runner.emit = emit
        with ExitStack() as stack:
            replay = stack.enter_context(patch.object(runner.trainer, "train_replay", wraps=runner.trainer.train_replay))
            norm_update = stack.enter_context(patch.object(norm, "update", wraps=norm.update))
            updates = [stack.enter_context(patch.object(optimizer, "step", wraps=optimizer.step))
                       for optimizer in optimizers]
            runner.prefill()
            prefill_seconds = perf_counter() - start
            assert runner.env_steps == runner.buffer.slot_count == warmup
            assert runner.completed_episodes == 5 and runner.updates == 0
            assert replay.call_count == norm_update.call_count == 0 and not any(step.called for step in updates)
            assert not any(optimizer.state for optimizer in optimizers)
            check_same(snapshot_before)
            for trajectory in runner.buffer.episodes.values():
                records = trajectory["records"]
                assert len(records) == horizon and records[-1]["done"]
                assert all(record["version"] == 0 for record in records)
                for current, following in zip(records, records[1:]):
                    np.testing.assert_array_equal(current["next_state"], following["state"])
                assert not records[-1]["next_state"].any()
            for i in range(1, 4):
                row = runner.step()
                assert row["update"] == replay.call_count == norm_update.call_count == i
                assert [step.call_count for step in updates] == [i] * 3
                assert row["buffer_slots"] == warmup + args.num_envs * i
                for key in runner.modules:
                    trained = getattr(runner.policy, key)
                    sampled = getattr(runner.sampler, key)
                    assert all(value.device.type == "cpu" for value in sampled.state_dict().values())
                    assert all(torch.equal(a.detach().cpu(), b) for a, b in
                               zip(trained.state_dict().values(), sampled.state_dict().values(), strict=True))
                print("UPDATE", name, i, f"{row['elapsed_s']:.2f}s", flush=True)
            assert any(not torch.equal(a, b) for a, b in zip(snapshot_before, snapshot(), strict=True))
            expected = runner.trainer.device.type
            assert all(t.device.type == expected for module in [*modules, norm] for t in module.state_dict().values())
            assert all(optimizer.state for optimizer in optimizers)
            for optimizer in optimizers:
                assert all(state["exp_avg"].device.type == state["exp_avg_sq"].device.type == expected
                           for state in optimizer.state.values())
            before = (runner.env_steps, runner.updates, runner.buffer.slot_count, runner.completed_episodes)
            frames = tuple(id(frame) for frame in runner.frames)
            rngs = [generator.get_state() for generator in runner.generators]
            learned = snapshot()
            start = perf_counter()
            runner.evaluate()
            eval_seconds = perf_counter() - start
            assert before == (runner.env_steps, runner.updates, runner.buffer.slot_count, runner.completed_episodes)
            assert frames == tuple(id(frame) for frame in runner.frames)
            assert all(torch.equal(generator.get_state(), state) for generator, state in zip(runner.generators, rngs))
            assert replay.call_count == norm_update.call_count == 3 and [step.call_count for step in updates] == [3] * 3
            check_same(learned)
        runner.save_checkpoint(output / "checkpoint.pt")
        checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=False)
        end = warmup + args.num_envs * 3
        assert checkpoint["update"] == 3 and checkpoint["env_steps"] == end
        steps = [row for row in rows if row["kind"] in ("train_step", "evaluation_step")]
        metrics = [row for row in rows if row["kind"] not in ("train_step", "evaluation_step")]
        for path, records in (("steps.jsonl", steps), ("metrics.jsonl", metrics)):
            (output / path).write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in records), encoding="utf-8")
        return dict(check_logs(metrics, steps, args, horizon, 3, [(3, end)]),
                    prefill_seconds=prefill_seconds, evaluation_seconds=eval_seconds,
                    zero_prefill_updates=True, evaluation_isolated=True,
                    device=expected, worker_pids=[process.pid for process in runner.processes])
    finally:
        runner.close()


def check_cli(output, device):
    """缩短回合，核对真实入口的训练周期、评估触发和日志分流。"""
    command = [sys.executable, "-B", str(ROOT / "experiments_v2/runs/online.py"), "--output", str(output),
               "--device", device, "--seed", "10", "--flight", "actor", "--placement", "actor",
               "--observation-mode", "raw", "--sequence-length", "4", "--total-cycles", "2",
               "--env-set", "scheduling.arrival_slots=5"]
    print("START CLI", json.dumps(command), flush=True)
    subprocess.run(command, check=True)
    root = output / "seed10"
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    steps = [json.loads(line) for line in (root / "steps.jsonl").read_text().splitlines()]
    args = SimpleNamespace(**metrics[0])
    assert sorted(path.name for path in (root / "checkpoints").iterdir()) == [
        "checkpoint_000009.pt", "checkpoint_000018.pt"]
    return check_logs(metrics, steps, args, 9, 18, [(9, 90), (18, 135)])


def check_episode_rows(rows, report, *, standalone=True):
    """独立用 JSON 日志还原单回合的逐步奖励、归属和终态。"""
    import math
    from collections import Counter

    assert len(rows) == 204 and [row["slot"] for row in rows] == list(range(204))
    assert [row["done"] for row in rows] == [False] * 203 + [True]
    fields = ("delay_reward", "energy_reward", "completion_reward", "timeout_reward", "task_reward")
    offers, terminals = {}, {}
    coverage = {True: Counter(), False: Counter()}
    active = 0
    max_reward_error = max_term_error = 0.
    for row in rows:
        assert row["arrival_open"] == (row["slot"] < 200)
        assert row["invalid_placements"] == 0
        assert len(row["offers"]) == row["arrivals"]
        assert len(row["settlements"]) == row["completed"] + row["timed_out"]
        active += row["arrivals"] - row["completed"] - row["timed_out"]
        assert active == row["active_dags"]
        for offer in row["offers"]:
            assert offer["dag_id"] not in offers
            offers[offer["dag_id"]] = offer
            coverage[offer["covered"]]["arrivals"] += 1
        delay = 0.
        for record in row["settlements"]:
            dag_id = record["dag_id"]
            assert dag_id not in terminals and dag_id in offers
            offer = offers[dag_id]
            assert (record["covered"], record["manager_uav"]) == (offer["covered"], offer["manager_uav"])
            if record["status"] == "timed_out":
                assert record["settled_time_s"] == offer["deadline_time_s"] and record["finish_time_s"] is None
            else:
                assert record["settled_time_s"] == record["finish_time_s"] <= offer["deadline_time_s"]
            coverage[offer["covered"]][record["status"]] += 1
            terminals[dag_id] = record
            delay += record["settled_time_s"] - offer["arrival_time_s"]
        assert math.isclose(delay, row["delay_s"], rel_tol=1e-14, abs_tol=1e-14)
        expected = (-delay / 120., -row["flight_energy_j"] / 1920., 2 * row["completed"],
                    -4 * row["timed_out"], .125 * row["finished_tasks"])
        logged = [row[field] for field in fields]
        max_term_error = max(max_term_error, *(abs(a - b) for a, b in zip(expected, logged)))
        max_reward_error = max(max_reward_error, abs(row["reward"] - sum(logged)),
                               abs(row["reward"] - sum(expected)))
    missing = len(offers.keys() - terminals.keys())
    assert missing == 0 and active == 0
    for covered, prefix in ((True, "covered"), (False, "uncovered")):
        for status, suffix in (("arrivals", "offers"), ("completed", "completed"), ("timed_out", "timed_out")):
            assert coverage[covered][status] == report[f"{prefix}_{suffix}"]
    early = {dag_id for dag_id, offer in offers.items() if offer["arrival_time_s"] <= 195.}
    assert (len(early), sum(terminals[i]["status"] == "completed" for i in early)) == (
        report["early_offers"], report["early_completed"],
    )
    assert (report["offers"], report["completed"], report["timed_out"]) == (
        len(offers), sum(row["completed"] for row in rows), sum(row["timed_out"] for row in rows),
    )
    if standalone:
        assert rows[-1]["arrival_env_steps"] == 200 and rows[-1]["dag_arrivals"] == len(offers)
    total = sum(row["reward"] for row in rows)
    return_error = abs(report["episode_return"] - total)
    assert return_error < 1e-10 and max_reward_error < 1e-10 and max_term_error < 1e-10
    return dict(step_sum=total, return_error=return_error, max_step_reward_error=max_reward_error,
                max_term_error=max_term_error, missing_ids=missing, duplicate_terminals=0, unknown_ids=0,
                last_steps=[{k: row[k] for k in ("slot", "arrivals", "completed", "timed_out", "finished_tasks",
                                                  "active_dags", "delay_s", "flight_energy_j", "reward", "done")}
                            for row in rows[-5:]])


def check_cross_slot(output):
    """以固定动作写真实训练、评估逐步日志，并核对计数和回报。"""
    import numpy as np
    from environment_v2.settings import load_settings
    from experiments_v2.checks.simulator import fixed_placements
    from experiments_v2.runs.metrics import FlightStats, StepCounts
    from experiments_v2.runs.online import OnlineRunner, build_args
    from experiments_v2.runs.worker import Environment

    output.mkdir(parents=True, exist_ok=True)
    settings = load_settings(ROOT / "config")
    args = build_args(device="cpu", train_seed=7, evaluation_seed=1, reward_mode="cross_slot",
                      observation_mode="raw", flight="actor", placement="actor", critic="mlp")
    runner = OnlineRunner.__new__(OnlineRunner)
    runner.args, runner.updates, runner.train_steps = args, 0, StepCounts()
    summary = {}
    for kind, seed, episode in (("train_step", args.train_seed, 1), ("evaluation_step", args.evaluation_seed, 0)):
        world = Environment(settings, args)
        frame = world.reset(seed, episode)
        counts = runner.train_steps if kind == "train_step" else StepCounts()
        actions = np.zeros((settings.uav.count, 2))
        metadata = {}
        crossing = []
        rows = []
        runner.emit = rows.append
        timing = {}
        flight = FlightStats(settings, world.env.region.centers, world.env.region.radius_m)
        while frame is not None:
            snapshot = world.snapshot
            if snapshot.slot in (200, 203):
                expected = np.float32((204 - snapshot.slot) / 204)
                assert frame["features"].state[-1] == expected
                timing[snapshot.slot] = float(expected)
            result = world.step((actions, fixed_placements(world.env, snapshot)))
            flight.add(snapshot, actions, world.env.uav.positions)
            counts.add([result])
            runner.emit_step(kind, 0, episode, seed, result, counts)
            row = rows[-1]
            metadata.update((record["dag_id"], record) for record in row["offers"])
            for record in row["settlements"]:
                offer = metadata[record["dag_id"]]
                ue = offer["ue_id"]
                manager_now = int(snapshot.manager_uav[ue])
                covered_now = bool(snapshot.coverage[ue, manager_now])
                if offer["arrival_time_s"] < snapshot.slot and (covered_now, manager_now) != (
                    offer["covered"], offer["manager_uav"],
                ):
                    crossing.append(dict(offer, settlement_slot=snapshot.slot,
                                         settlement_covered_now=covered_now, settlement_manager_now=manager_now,
                                         settled_time_s=record["settled_time_s"], status=record["status"]))
            frame = result["frame"]
        assert runner.train_steps.env_steps == 204
        if kind == "evaluation_step":
            assert rows[-1]["evaluation_env_steps"] == 204 and rows[0]["evaluation_env_steps"] == 1
            assert {row["env_steps"] for row in rows} == {204}
        else:
            assert [row["env_steps"] for row in rows] == list(range(1, 205))
        assert len(flight.report()) == 11 and flight.report()[-1]["start_slot"] == 200
        assert flight.report()[-1]["covered_share"] is None
        assert flight.counts["speed_mps"][-1, 1] == 4 * settings.uav.count * settings.scheduling.slot_duration_s
        raw = output / f"{kind}.jsonl"
        raw.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
        report = result["metrics"]
        metrics = dict(report, **check_episode_rows(
            [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()], report,
        ))
        metrics.update(time_feature=timing, crossing_count=len(crossing), crossing_samples=crossing[:3],
                       counts=runner.step_counts(kind, counts), last_flight_segment=flight.report()[-1])
        assert metrics["crossing_count"] > 0
        assert not (world.env.runtime.dag_runtimes or world.env.runtime.channels
                    or world.env.runtime._waiting_routes or world.env.runtime._events)
        summary[kind] = metrics
    (output / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def runner_counts(runner):
    """记录训练计数和缓存大小。"""
    return dict(vars(runner.train_steps), update=runner.updates,
                completed_episodes=runner.completed_episodes, buffer_slots=runner.buffer.slot_count,
                episodes=list(runner.episodes), next_episode=runner.next_episode)


def same_state(a, b):
    """逐项比较模型、优化器及随机状态里的真实值。"""
    import torch
    if isinstance(a, torch.Tensor):
        return torch.equal(a.detach().cpu(), b.detach().cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
    return a == b


def get_states(runner):
    """复制训练及同步采样端的状态。"""
    from copy import deepcopy
    return deepcopy({
        **{name: getattr(runner.policy, name).state_dict() for name in runner.modules},
        **{name: getattr(runner.trainer, name).state_dict() for name in runner.optimizers},
        "value_normalizer": runner.trainer.value_normalizer.state_dict(),
        "sampler": {name: getattr(runner.sampler, name).state_dict() for name in runner.modules},
    })


def check_replay_edges(runner):
    """用真实缓存的五段验证段末 GAE 与空放置帧。"""
    import math
    import numpy as np
    import torch
    from copy import deepcopy

    class Selected:
        """选前五条轨迹，并让前两段分别结束于两个指定边界。"""

        def __init__(self):
            self.starts = iter((72, 76, 76, 76, 76))

        def choice(self, count, size, replace):
            assert count == size == 5 and not replace
            return range(size)

        def integers(self, stop):
            start = next(self.starts)
            assert 0 <= start < stop
            return start

    trainer, norm = runner.trainer, runner.trainer.value_normalizer
    batch, stats, segments = runner.buffer.sample(5, Selected(), runner.round, runner.updates)
    assert stats["unique_sampled_slots"] == 640 and len({episode for episode, _ in segments}) == 5
    empty = 0
    for i, (episode, start) in enumerate(segments):
        records = runner.buffer.episodes[episode]["records"][start:start + 128]
        assert [(item["episode"], item["slot"]) for item in records] == [
            (episode, slot) for slot in range(start, start + 128)
        ]
        for j, item in enumerate(records):
            if item["slot"] >= 200:
                assert item["placements"].size == item["placement_log_probs"].size == 0
                assert batch["task_counts"][i * 128 + j] == 0
                assert item["flight"].shape == (5, 2)
                empty += 1
    assert empty == 16
    torch.testing.assert_close(batch["states"][127, -1], torch.tensor(5 / 204))
    torch.testing.assert_close(batch["next_states"][127, -1], torch.tensor(4 / 204))
    assert not batch["next_states"][255].any()
    norm_state = deepcopy(norm.state_dict())
    before = get_states(runner)
    uses = [[record["uses"] for record in trajectory["records"]]
            for trajectory in runner.buffer.episodes.values()]
    for (episode, start), counts in zip(segments, uses):
        for idx in range(start, start + 128):
            counts[idx] -= 1
    with torch.no_grad():
        mean, variance = norm.running_mean_var()
        following = runner.policy.critic(batch["next_states"].to(trainer.device)).cpu()
        following = following * variance.sqrt().cpu() + mean.cpu()
    advantage_shapes = {}

    def observe(inputs):
        advantage_shapes.update(tasks=len(inputs["placement_advantages"]), total=int(inputs["task_counts"].sum()),
                                flights=len(inputs["flight_advantages"]), slots=len(inputs["returns"]))
        assert advantage_shapes["tasks"] == advantage_shapes["total"]
        assert advantage_shapes["flights"] == 5 * advantage_shapes["slots"] == 3200
        return {}, None

    with patch.object(trainer, "ppo_update", side_effect=observe):
        trainer.train_replay(batch)
    norm.load_state_dict(norm_state)
    assert same_state(before, get_states(runner))
    for trajectory, counts in zip(runner.buffer.episodes.values(), uses):
        for record, count in zip(trajectory["records"], counts):
            record["uses"] = count
    ends = []
    for index, slot in ((127, 199), (255, 203)):
        done = bool(batch["dones"][index].item())
        reward = batch["rewards"][index].item()
        following_value = following[index].item()
        expected = reward if done else reward + runner.args.gamma * following_value
        actual = trainer.replay_targets[index].item()
        assert done == (slot == 203)
        assert math.isclose(expected, actual, rel_tol=1e-6, abs_tol=1e-5)
        if done:
            assert math.isclose(actual, reward, rel_tol=0., abs_tol=1e-6)
        else:
            assert not np.isclose(actual, reward, atol=1e-5)
        ends.append(dict(slot=slot, episode=segments[index // 128][0],
                         start=segments[index // 128][1], done=done, reward=reward,
                         next_value=following_value, expected=expected, target=actual))
    return dict(ends=ends, empty_placement_frames=empty, **advantage_shapes)


def check_fixed_logs(seed):
    """从十个逐步回合重新累计两套按时率，核对实际日志。"""
    from collections import defaultdict

    def read(path):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)

    metrics = list(read(seed / "metrics.jsonl"))
    episodes = {row["episode"]: row for row in metrics if row["kind"] == "evaluation_episode"}
    rows = defaultdict(list)
    for row in read(seed / "steps.jsonl"):
        if row["kind"] == "evaluation_step":
            rows[row["episode"]].append(row)
    assert set(episodes) == set(rows) == set(range(10))
    counts, max_error = [], 0.
    for ep, group in rows.items():
        report = episodes[ep]
        assert all(row["seed"] == 1 and row["update"] == 204 and row["env_steps"] == 2040 for row in group)
        checks = check_episode_rows(group, report, standalone=False)
        max_error = max(max_error, checks["return_error"], checks["max_step_reward_error"])
        counts.append([report[k] for k in ("completed", "offers", "early_completed", "early_offers")])
    total = [sum(column) for column in zip(*counts)]
    evaluation, = [row for row in metrics if row["kind"] == "evaluation"]
    assert [evaluation[k] for k in ("completed", "offers", "early_completed", "early_offers")] == total
    assert evaluation["evaluation_env_steps"] == 2040 and evaluation["arrival_env_steps"] == 2000
    assert evaluation["dag_arrivals"] == total[1]
    return dict(all_counts=total[:2], early_counts=total[2:], episodes=counts, max_reward_error=max_error)


def check_resume(online, output, source, device):
    """用正式恢复参数、历史复制和 runner 验证补采样及首个更新。"""
    from environment_v2.settings import load_settings

    path = source / "checkpoints/latest.pt"
    original_argv = sys.argv
    sys.argv = ["online.py", "--resume", str(path), "--output", str(output), "--device", device]
    try:
        config, _, args, resume, checkpoint = online.parse_options()
    finally:
        sys.argv = original_argv
    output.mkdir()
    with (output / "metrics.jsonl").open("w", encoding="utf-8") as metrics, (
        output / "steps.jsonl"
    ).open("w", encoding="utf-8") as steps:
        best = online.copy_history(resume, checkpoint, metrics, steps)

        def emit(row):
            stream = steps if row["kind"] in ("train_step", "evaluation_step") else metrics
            stream.write(json.dumps(row, allow_nan=False) + "\n")

        runner = online.OnlineRunner(load_settings(config), args, emit, checkpoint=checkpoint)
        try:
            restored = runner_counts(runner)
            state = get_states(runner)
            assert all(same_state(state[key], checkpoint[key])
                       for key in (*runner.modules, *runner.optimizers, "value_normalizer"))
            assert same_state(runner.rng.bit_generator.state, checkpoint["numpy_rng"])
            assert all(same_state(state["sampler"][key], checkpoint[key]) for key in runner.modules)
            assert not runner.buffer.episodes and restored["episodes"] == list(range(10, 15))
            assert (runner.env_steps, runner.updates, runner.completed_episodes) == (2040, 204, 10)
            runner.prefill()
            refill = runner_counts(runner)
            assert same_state(state, get_states(runner)) and runner.updates == 204
            assert list(runner.buffer.episodes) == list(range(10, 15))
            assert (runner.env_steps, runner.train_steps.arrival_env_steps, runner.completed_episodes,
                    runner.buffer.slot_count) == (3060, 3000, 15, 1020)
            row = runner.step()
            resumed = runner_counts(runner)
            assert (row["update"], runner.env_steps, row["unique_sampled_slots"]) == (205, 3065, 640)
            assert all(not same_state(state[k], get_states(runner)[k]) for k in runner.modules)
            runner.save_checkpoint(output / "checkpoint_000205.pt")
            print("RESUME_UPDATE", resumed, flush=True)
        finally:
            runner.close()
    appended = {}
    for name in ("steps.jsonl", "metrics.jsonl"):
        with (source / name).open("rb") as left, (output / name).open("rb") as right:
            for line in left:
                assert line == right.readline()
            appended[name] = [json.loads(line) for line in right]
            assert appended[name][0]["env_steps"] == 2045 and appended[name][-1]["env_steps"] == 3065
    assert len(appended["steps.jsonl"]) == 1025
    assert [row["update"] for row in appended["metrics.jsonl"] if row["kind"] == "update"] == [205]
    return dict(restored=restored, prefill=refill, first_update=resumed, prefix_matches=True,
                best_update=best["update"], checkpoint_keys_matched=True,
                appended_steps=len(appended["steps.jsonl"]),
                appended_metrics=len(appended["metrics.jsonl"]))


def check_online_cycle(output, device, case):
    """通过正式入口执行一周期并捕获预采样、更新、评估和恢复证据。"""
    import math
    from copy import deepcopy
    import torch
    from experiments_v2.runs import online

    output.mkdir(parents=True, exist_ok=False)
    destination = output / "run"
    args = ["online.py", "--output", str(destination), "--device", device, "--seed", "10",
            "--flight", "actor", "--placement", "actor", "--critic", "mlp",
            "--reward-mode", "cross_slot", "--checkpoint-every", "1"]
    if case == "NNM":
        args += ["--observation-mode", "raw"]
    else:
        args += ["--flight-encoder", "hgnn", "--placement-actor", "hgnn", "--observation-mode", "train"]
    original = online.OnlineRunner
    report = {}
    begin = perf_counter()

    def progress(label, result):
        report[label] = result
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(label, json.dumps(result), f"{perf_counter()-begin:.1f}s", flush=True)

    class CheckedRunner(original):
        """记录正式入口执行过程，保留原始 PPO 和评估调用。"""

        def __init__(self, *values, **kwargs):
            super().__init__(*values, **kwargs)
            progress("workers", self.worker_info)

        def prefill(self):
            before = get_states(self)
            started = perf_counter()
            super().prefill()
            assert same_state(before, get_states(self))
            assert not any(getattr(self.trainer, name).state for name in self.optimizers)
            assert (self.env_steps, self.train_steps.arrival_env_steps, self.updates,
                    self.completed_episodes, self.buffer.slot_count) == (1020, 1000, 0, 5, 1020)
            assert list(self.buffer.episodes) == list(range(5))
            progress("prefill", dict(runner_counts(self), elapsed_s=perf_counter()-started))
            progress("gae", check_replay_edges(self))

        def step(self, learn=True):
            first = learn and self.updates == 0
            if first:
                before = get_states(self)
            empty_tail = []
            if learn and "empty_ppo" not in report:
                replay = self.trainer.train_replay

                def inspect(batch):
                    time = batch["states"][:, -1]
                    tail = time <= 4 / 204
                    assert not batch["task_counts"][tail].any()
                    losses = replay(batch)
                    if tail.any():
                        empty_tail.append(dict(frames=int(tail.sum()), actual_tasks=int(batch["task_counts"].sum()),
                                               placement_loss=losses["placement_policy_loss"],
                                               placement_update_skipped=losses["placement_update_skipped"]))
                    return losses

                with patch.object(self.trainer, "train_replay", side_effect=inspect):
                    row = super().step(learn)
            else:
                row = super().step(learn)
            if empty_tail:
                progress("empty_ppo", dict(empty_tail[0], update=self.updates))
            if learn:
                assert row["unique_sampled_slots"] == 640
                assert row["sequence_count"] == 5 and row["sequence_length"] == 128
                assert all(math.isfinite(row[key]) for key in
                           ("value_loss", "flight_policy_loss", "placement_policy_loss"))
            if first:
                after = get_states(self)
                changes = {name: max(float((after[name][k] - value).abs().max())
                                     for k, value in before[name].items() if value.is_floating_point())
                           for name in self.modules}
                assert all(value > 0 for value in changes.values())
                assert all(same_state(after[name], after["sampler"][name]) for name in self.modules)
                assert all({int(v["step"].item()) for v in after[name]["state"].values()} == {1}
                           for name in self.optimizers)
                assert (self.env_steps, self.updates) == (1025, 1)
                progress("first_update", dict(runner_counts(self), changes=changes,
                         elapsed_s=row["elapsed_s"], device=str(self.trainer.device),
                         valuenorm_mean=row["valuenorm_mean"], valuenorm_variance=row["valuenorm_variance"],
                         losses={k: row[k] for k in ("value_loss", "flight_policy_loss", "placement_policy_loss")}))
            elif learn and self.updates % 25 == 0:
                print("UPDATE", self.updates, "elapsed", round(perf_counter()-begin, 1), flush=True)
            elif not learn and self.round % 50 == 0:
                print("PREFILL", self.env_steps, "elapsed", round(perf_counter()-begin, 1), flush=True)
            return row

        def evaluate(self, episodes=None):
            assert "evaluation" not in report
            assert "empty_ppo" in report
            assert (self.env_steps, self.train_steps.arrival_env_steps, self.updates,
                    self.completed_episodes, self.buffer.slot_count) == (2040, 2000, 204, 10, 2040)
            counts, state = runner_counts(self), get_states(self)
            usage = [record["uses"] for episode in self.buffer.episodes.values() for record in episode["records"]]
            frames = list(self.frames)
            rng = deepcopy(self.rng.bit_generator.state)
            generators = [g.get_state() for g in self.generators]
            print("EVALUATION_START", counts, flush=True)
            row = super().evaluate(episodes)
            assert runner_counts(self) == counts and same_state(state, get_states(self))
            assert usage == [record["uses"] for episode in self.buffer.episodes.values() for record in episode["records"]]
            assert all(a is b for a, b in zip(frames, self.frames))
            assert same_state(rng, self.rng.bit_generator.state)
            assert same_state(generators, [g.get_state() for g in self.generators])
            progress("evaluation", dict(train=counts, eval_steps=row["evaluation_env_steps"],
                                        eval_arrival_steps=row["arrival_env_steps"], return_=row["episode_return"],
                                        seconds=row["evaluation_s"], isolated=True))
            return row

    original_argv = sys.argv
    sys.argv = args
    print("ONLINE_ARGS", json.dumps(args), flush=True)
    try:
        with patch.object(online, "OnlineRunner", CheckedRunner):
            online.main()
    finally:
        sys.argv = original_argv
    seed = destination / "seed10"
    progress("fixed_counts", check_fixed_logs(seed))
    checkpoints = seed / "checkpoints"
    names = ("latest.pt", "best.pt", "checkpoint_000204.pt")
    assert {file.name for file in checkpoints.iterdir()} == set(names)
    values = [torch.load(checkpoints / file, map_location="cpu", weights_only=False) for file in names]
    assert all(same_state(values[0], state) for state in values[1:])
    progress("checkpoint", dict(files=list(names), update=values[0]["update"],
                               env_steps=values[0]["env_steps"], next_episode=values[0]["next_episode"]))
    progress("resume", check_resume(online, output / "resume", seed, device))


def main():
    """在隔离副本验收轨迹抽样及NNM、HHM的真实更新。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross-slot", action="store_true")
    parser.add_argument("--online-cycle", choices=("NNM", "HHM"))
    parser.add_argument("--resume-cycle", type=Path, help="原周期结果目录，单独复验恢复")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    options = parser.parse_args()
    if options.cross_slot:
        check_cross_slot(options.output or ROOT / "output/checks/sequence")
        return
    if options.output is None:
        parser.error("轨迹与更新验收需要 --output")
    if options.resume_cycle:
        from experiments_v2.runs import online

        report = check_resume(online, options.output, options.resume_cycle / "run/seed10", options.device)
        (options.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report), flush=True)
        return
    if options.online_cycle:
        check_online_cycle(options.output, options.device, options.online_cycle)
        return
    options.output.mkdir(parents=True, exist_ok=False)
    report = options.output / "report.json"
    result = dict(buffer=check_buffer(), gae=check_gae(), runs={})
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("BUFFER_GAE_PASS", flush=True)
    result["cli"] = check_cli(options.output / "cli", options.device)
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("CLI_PASS", flush=True)
    for name, overrides in (("NNM", dict(observation_mode="raw")),
                            ("HHM", dict(flight_encoder="hgnn", placement_actor="hgnn", reward_mode="energy"))):
        print("START", name, flush=True)
        result["runs"][name] = check_run(options.output / name, options.device, name, overrides)
        report.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("PASS", name, flush=True)
    print("SEQUENCE_PASS", flush=True)


if __name__ == "__main__":
    main()

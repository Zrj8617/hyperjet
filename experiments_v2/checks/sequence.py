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
        assert abs(row["reward"] + row["delay_penalty"] + row["energy_penalty"]) < 1e-12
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
    horizon = settings.scheduling.arrival_slots
    assert (args.num_envs, args.buffer_capacity, args.batch_size, args.sequence_length, horizon) == (5, 10000, 5, 128, 200)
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
            assert runner.env_steps == runner.buffer.slot_count == 1000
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
                assert row["buffer_slots"] == 1000 + 5 * i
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
        assert checkpoint["update"] == 3 and checkpoint["env_steps"] == 1015
        steps = [row for row in rows if row["kind"] in ("train_step", "evaluation_step")]
        metrics = [row for row in rows if row["kind"] not in ("train_step", "evaluation_step")]
        for path, records in (("steps.jsonl", steps), ("metrics.jsonl", metrics)):
            (output / path).write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in records), encoding="utf-8")
        return dict(check_logs(metrics, steps, args, horizon, 3, [(3, 1015)]),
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
        "checkpoint_000005.pt", "checkpoint_000010.pt"]
    return check_logs(metrics, steps, args, 5, 10, [(5, 50), (10, 75)])


def main():
    """在隔离副本验收轨迹抽样及NNM、HHM的真实更新。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    options = parser.parse_args()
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

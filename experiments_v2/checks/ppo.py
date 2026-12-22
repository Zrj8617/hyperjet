"""检查改派版双头 PPO 的动作计权、跨局目标和三批真实更新。"""

import json
import pickle
from copy import deepcopy
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments_v2.runs import online
from experiments_v2.checks.disk import compare, get_seeds


GROUPS = {"A": ("raw", "action"), "B": ("raw", "owner"),
          "C": ("train", "action"), "D": ("train", "owner")}


def print_record(**row):
    """按行输出证据并拒绝非有限统计。"""
    print(json.dumps(row, allow_nan=False, ensure_ascii=False), flush=True)


def check_losses(settings, path):
    """用独立标量答案及整图反传核对两个分母、空批和分块梯度。"""
    from methods_v2.learning.mappo import action_terms, placement_weights

    args = online.build_args(train_seed=7)
    runner = online.OnlineRunner(settings, args, lambda row: None, parallel=False, pool_dir=path/"empty")
    try:
        trainer = runner.trainer
        actor = runner.policy.actor
        values = torch.zeros(256, 1, device="cuda")
        done = torch.zeros_like(values)
        done[-1] = 1
        rewards = torch.ones_like(values)
        rewards[128:] = 3
        adv = trainer.segment_advantages(dict(dones=done,rewards=rewards),values,values+2)
        np.testing.assert_allclose(adv[[127,255],0].cpu(),[2.98,3.],atol=1e-6)
        print_record(test="segment_end", slot=[127,199],targets=adv[[127,255],0].tolist())
        owners = torch.tensor([0, 5, 5, 5], device="cuda")
        ratios = torch.tensor([1.4, .6, .6, .6], device="cuda")
        entropy = torch.tensor([.1, .2, .4, .6], device="cuda")
        for mode, expected in (("action", [-.75, .95, .325]), ("owner", [-.9, 1.1, .25])):
            w = placement_weights(owners, mode)
            answers = [action_terms(ratios.log(), torch.zeros_like(ratios),
                                    torch.full_like(ratios, sign), entropy, w, args.clip_param)
                       for sign in (1, -1)]
            actual = [answers[0][0].item(), answers[1][0].item(), answers[0][1].item()]
            np.testing.assert_allclose(actual, expected, atol=2e-7)
            print_record(test="uneven", mode=mode, actual=actual, expected=expected, weights=w.tolist())
        from methods_v2.mappo.buffer import pack_joint_samples
        samples = []
        for i in range(2):
            f = runner.frames[i]["features"]
            _, sample, _ = runner.sampler.act(f, None, deterministic=True)
            sample.update(env_id=i, episode=i, slot=0, version=0, done=False, reward=0.,
                          landing=np.zeros((5, 2)))
            samples.append(sample)
        batch = {k: v.cuda() for k, v in pack_joint_samples(samples).items()}
        assert batch["task_counts"].min() >= 3
        indices = [0, *range(int(batch["task_counts"][0]), int(batch["task_counts"][0]) + 3)]
        for key in ("placements", "placement_log_probs", "task_features", "available_actions"):
            batch[key] = batch[key][indices]
        batch["owners"] = owners
        batch["flight_advantages"] = torch.linspace(-1, 1, 10, device="cuda")[:, None]
        batch["placement_advantages"] = batch["flight_advantages"][owners]
        batch["placement_log_probs"] -= ratios.log()[:, None]
        for mode in ("action", "owner", "empty"):
            if mode == "empty":
                for key in ("placements", "placement_log_probs", "task_features", "available_actions",
                            "owners", "placement_advantages"):
                    batch[key] = batch[key][:0]
            batch["placement_weights"] = placement_weights(batch["owners"], "action" if mode == "empty" else mode)
            rng = torch.cuda.get_rng_state()
            actor.zero_grad(set_to_none=True)
            _, flight, hf, placement, ho = runner.policy.evaluate_actions(batch)

            def losses(logs, head):
                ratio = (logs - batch[head + "_log_probs"]).exp()
                adv = batch[head + "_advantages"]
                return -torch.minimum(adv * ratio, adv * ratio.clamp(.8, 1.2)).flatten()

            lf = losses(flight, "flight").mean()
            lo = losses(placement, "placement")
            if mode == "owner":
                lo, ho = [(x[0] + x[1:].mean()) / 2 for x in (lo, ho)]
            elif mode == "empty":
                lo = ho = lf.new_zeros(())
            else:
                lo, ho = lo.mean(), ho.mean()
            (.5 * (lf + lo - .01 * (hf + ho))).backward()
            reference = {n: p.grad.clone() for n, p in actor.named_parameters() if p.grad is not None}
            for size in (4, 2, 1):
                torch.cuda.set_rng_state(rng)
                trainer.placement_chunk_size = size
                row = trainer.backward_heads(batch)
                values = [row[k] for k in ("flight_loss", "placement_loss", "flight_entropy", "placement_entropy")]
                np.testing.assert_allclose(values, [x.item() for x in (lf, lo, hf, ho)], atol=1e-6)
                errors = []
                for name, p in actor.named_parameters():
                    if mode == "empty" and name.startswith(("scorer.", "placement.")):
                        assert p.grad is None
                    else:
                        torch.testing.assert_close(p.grad, reference[name], atol=2e-6, rtol=1e-5)
                        errors.append((p.grad - reference[name]).abs().max().item())
                print_record(test="gradient", mode=mode, size=size, error=max(errors), **row)
        assert not trainer.actor_optimizer.state and not trainer.critic_optimizer.state
    finally:
        runner.close()


def check_gae(data, runner, version, mean, var):
    """按独立片段显式加权残差，核对当前价值、真实下一状态和行为版本。"""
    arrays = {k: v.detach().cpu().numpy() for k, v in data.items()}
    n = 640
    episode = arrays["episode"]
    slot = arrays["slot"]
    assert len(np.unique(episode)) == 5 and episode.max() < 10
    for start in range(0,n,128):
        part = slice(start,start+128)
        ep, t = int(episode[start]), int(slot[start])
        assert 0 <= t <= 72 and (episode[part] == ep).all()
        np.testing.assert_array_equal(slot[part], np.arange(t,t+128))
        refs = runner.buffer.read(ep,t,128)
        for field in ("flight_log_probs","placement_log_probs","keys","task_features","placements",
                      "available_actions","flight","command","landing","observations"):
            begin, end = (5*start,5*(start+128)) if field in (
                "observations","flight","flight_log_probs","command","landing") else (
                    arrays["task_counts"][:start].sum(),arrays["task_counts"][:start+128].sum())
            np.testing.assert_array_equal(arrays[field][begin:end],np.concatenate([s[field] for s in refs]))
        np.testing.assert_array_equal(arrays["states"][part],np.stack([s["state"] for s in refs]))
        np.testing.assert_array_equal(arrays["next_states"][part],np.stack([s["next_state"] for s in refs]))
        np.testing.assert_array_equal(arrays["next_states"][start:start+127],arrays["states"][start+1:start+128])
    for key, expected in (("env_id",episode%5),("local_episode",episode//5),
                          ("version",np.zeros(n)),("dones",slot==199)):
        np.testing.assert_array_equal(arrays[key].ravel(),expected)
    assert arrays["states"].shape == (n, 317) and arrays["observations"].shape == (5*n, 59)
    assert arrays["task_features"].shape[1:] == (6, 27)
    owners = arrays["owners"]
    step = np.repeat(np.arange(n), arrays["task_counts"])
    np.testing.assert_array_equal(owners // 5, step)
    assert arrays["available_actions"][np.arange(len(step)), arrays["placements"].ravel()].all()
    groups, counts = np.unique(owners, return_counts=True)
    weights = arrays["placement_weights"]
    expected = 1 / len(owners) if runner.args.placement_average == "action" else (
        1 / (len(groups) * counts[np.searchsorted(groups, owners)]))
    np.testing.assert_allclose(weights, expected, rtol=2e-7)
    with torch.no_grad():
        current = runner.sampler.critic(torch.from_numpy(arrays["states"])).numpy().ravel()
        tail = runner.sampler.critic(torch.from_numpy(arrays["next_states"][127::128])).numpy().ravel()
    np.testing.assert_allclose(arrays["value_preds"].ravel(),current,atol=1e-5,rtol=2e-6)
    values = arrays["value_preds"].astype(float).ravel()*np.sqrt(var)+mean
    rewards = arrays["rewards"].astype(float).ravel()
    tail = (tail.astype(float)*np.sqrt(var)+mean)*(slot[127::128]!=199)
    np.testing.assert_allclose(arrays["bootstrap"],tail,atol=2e-4,rtol=2e-6)
    adv = np.empty(n)
    for j, end in enumerate(tail):
        idx = np.arange(128*j,128*(j+1))
        delta = rewards[idx] + .99 * np.r_[values[idx[1:]], end] - values[idx]
        decay = (.99 * .95) ** np.arange(len(idx))
        adv[idx] = np.convolve(delta[::-1], decay)[:len(idx)][::-1]
    target = values + adv
    standardized = (adv - adv.mean()) / (adv.std() + 1e-5)
    np.testing.assert_allclose(arrays["returns"].ravel(), target, atol=2e-4, rtol=2e-6)
    np.testing.assert_allclose(arrays["advantages"].ravel(), standardized, atol=3e-5)
    np.testing.assert_array_equal(arrays["flight_advantages"], arrays["advantages"].repeat(5, axis=0))
    np.testing.assert_array_equal(arrays["placement_advantages"], arrays["advantages"][step])
    np.testing.assert_array_equal(arrays["value_preds"], arrays["values"])
    return dict(bootstrap=arrays["bootstrap"].tolist(), groups=len(groups), actions=len(step),
                episode_sizes=np.bincount(episode)[np.unique(episode)].tolist(),
                return_error=float(abs(arrays["returns"].ravel() - target).max()),
                advantage_error=float(abs(arrays["advantages"].ravel() - standardized).max()))


def check_sync(runner):
    """逐参数比对 GPU 更新网络和独立 CPU 采样副本。"""
    for key in runner.modules:
        trained, sampled = getattr(runner.policy, key), getattr(runner.sampler, key)
        for a, b in zip(trained.parameters(), sampled.parameters(), strict=True):
            assert a.is_cuda and not b.is_cuda and torch.equal(a.cpu(), b)
    assert all(p.is_cuda for p in runner.trainer.value_normalizer.parameters())


def check_adam(runner, steps):
    """核对优化器参数归属、逐参数步数及实际更新状态设备。"""
    for name, key in zip(runner.optimizers, runner.modules, strict=True):
        opt = getattr(runner.trainer, name)
        params = [p for group in opt.param_groups for p in group["params"]]
        assert len(params) == len(set(params))
        assert set(params) == set(getattr(runner.policy, key).parameters())
        assert all(group["lr"] == .0005 for group in opt.param_groups)
        if not steps:
            assert not opt.state
            continue
        for p in params:
            state = opt.state[p]
            assert state["step"].item() == steps
            assert all(x.is_cuda and torch.isfinite(x).all() for x in state.values())
            assert torch.isfinite(p).all()


def check_checkpoint(runner, path):
    """核对模型和局中断点的场景、动作采样及环境进度。"""
    from methods_v2.mappo.policy import checkpoint_args

    state = torch.load(path, map_location="cpu", weights_only=False)
    for key in (*runner.modules, "value_normalizer"):
        assert all(not v.is_cuda for v in state[key].values())
    for key in runner.optimizers:
        assert all(not v.is_cuda for item in state[key]["state"].values() for v in item.values())
    restored = ProductionRunner(runner.settings, checkpoint_args(state["args"]),
                                   lambda row: None, parallel=False, checkpoint=state, pool_dir=path.parent/"readback")
    try:
        check_sync(restored)
        check_adam(restored, 15)
        assert restored.env_steps == 2015 and restored.updates == 3
        assert len(set(runner.env_seeds)) == 5 and restored.env_seeds == runner.env_seeds
        assert restored.local_episodes == runner.local_episodes == [2] * 5
        assert restored.episodes == runner.episodes == list(range(10, 15))
        assert restored.next_episode == runner.next_episode == 15
        for i, env in enumerate(restored.environments):
            assert env.snapshot.slot == len(state["rollouts"][i]["actions"]) == 3
            assert env.seed == runner.env_seeds[i] and env.episode == 2
            assert torch.equal(runner.generators[i].get_state(), restored.generators[i].get_state())
            left, right = (x.frames[i]["features"] for x in (runner, restored))
            assert left.keys == right.keys
            for field in ("observations", "state", "task_features", "owners", "available_actions"):
                np.testing.assert_array_equal(getattr(left, field), getattr(right, field))
        torch.testing.assert_close(restored.trainer.value_normalizer.state_dict(),
                                   runner.trainer.value_normalizer.state_dict(), rtol=0, atol=0)
        for key in runner.optimizers:
            compare(getattr(runner.trainer,key).state_dict(),getattr(restored.trainer,key).state_dict())
        compare(restored.buffer.offsets, runner.buffer.offsets)
        assert restored.buffer.slot_count == 2015
        for ep in range(10,15):
            compare(restored.buffer.read(ep,0,3),runner.buffer.read(ep,0,3))
        draw = runner.buffer.sample(5,deepcopy(runner.rng),3)
        again = restored.buffer.sample(5,restored.rng,3)
        compare(draw[0],again[0])
        compare(draw[1]["segments"],again[1]["segments"])
        print_record(test="readback",segments=again[1]["segments"],steps=restored.env_steps,differences=0)
        f = runner.frames[0]["features"]
        with torch.no_grad():
            outputs = []
            for policy in (runner.sampler, restored.sampler):
                flight, placement = policy.actor(*(torch.from_numpy(x) for x in
                    (f.observations, f.task_features, f.owners, f.available_actions)))
                outputs.append((flight.mean, flight.stddev, placement.probs,
                                policy.critic(torch.from_numpy(f.state)[None])))
            torch.testing.assert_close(*outputs, rtol=0, atol=0)
            torch.save((f, outputs[0]), path.parent / "fixed.pt")
    finally:
        restored.close()


ProductionRunner = online.OnlineRunner


def check_group(name, path):
    """复用正式参数解析、批次循环、计数、写盘、保存和续训，仅挂接验收取证。"""
    from experiments_v2.checks.access import get_weights, summarize_weights

    mode, average = GROUPS[name]
    parse = online.parse_options
    started = perf_counter()
    reference = path.parent.parent / "streams/reference.pkl"
    q019 = []

    def options():
        config, output, args, resume, checkpoint = parse()
        args.record_inputs = args.record_weights = True
        assert (args.num_envs, args.initial_episodes, args.sequence_length, args.ppo_epoch,
                args.num_mini_batch, args.gamma, args.gae_lambda, args.reward_mode, args.device,
                args.clip_param, args.entropy_coef, args.value_loss_coef, args.huber_delta,
                args.max_grad_norm) == (5, 2, 128, 5, 1, .99, .95, "v1", "cuda", .2, .01, 1., 10., 10.)
        assert (args.buffer_capacity,args.batch_size,args.placement_average,args.observation_mode,
                args.train_seed,args.eval_every,args.checkpoint_every)==(1000000,5,average,mode,7,0,1)
        assert args.total_cycles==(2 if resume else 3)
        return config, output, args, resume, checkpoint

    class CheckedRunner(online.OnlineRunner):
        """保留生产主循环，检查采样前的外生输入及每次真实更新。"""

        def __init__(self, settings, args, emit, **kwargs):
            super().__init__(settings,args,emit,**kwargs)
            self.offset=self.updates
            assert len(self.processes)==5 and all(p.is_alive() for p in self.processes)
            assert all(not item["torch_loaded"] for item in self.worker_info)
            assert self.env_seeds==get_seeds() and len(set(self.env_seeds))==5
            check_sync(self)
            check_adam(self,5*self.offset)
            print_record(group=name, args=vars(args), workers=self.worker_info, seeds=self.env_seeds)
            self.ref = reference.open("rb")
            for _ in range(self.env_steps):
                pickle.load(self.ref)
            if self.offset:
                assert self.env_steps == self.buffer.slot_count == 2005 and self.offset==1
                assert self.local_episodes==[2]*5 and self.episodes==list(range(10,15))
                compare(capture(self),load(path.parent/"C"/"boundary1.pt"))
            else:
                torch.save(capture(self),path/"policy0.pt")
            self.calls = []
            for obj, method in ((self.trainer.actor_optimizer,"step"), (self.trainer.critic_optimizer,"step"),
                                (self.trainer.value_normalizer,"update"), (self,"sync_policy")):
                from unittest.mock import Mock
                tracker = Mock(wraps=getattr(obj,method))
                setattr(obj,method,tracker)
                self.calls.append(tracker)

        def prefill(self):
            """预采两局结束前不触发任何更新。"""
            super().prefill()
            assert self.env_steps==self.buffer.slot_count==2000 and not any(c.call_count for c in self.calls)
            assert self.completed_episodes==10 and self.next_episode==15
            for i in range(5):
                end=self.buffer.read(i,199,1)[0]
                start=self.buffer.read(i+5,0,1)[0]
                assert end["done"] and not end["next_state"].any() and not start["done"]
                assert end["local_episode"]==0 and start["local_episode"]==1
                assert end["env_id"]==start["env_id"]==i
            print_record(test="prefill",steps=self.env_steps,updates=self.updates,bytes=self.buffer.bytes)

        def emit_step(self, kind, env_id, episode, seed, result, counts):
            """逐时隙逐值比对独立参考，不用飞行结果筛选样本。"""
            assert kind=="train_step" and not result["invalid"]
            i,env_seed,local,t,expected=pickle.load(self.ref)
            assert (i,env_seed,local,t,local*5+i)==(env_id,self.env_seeds[i],self.local_episodes[i],result["slot"],episode)
            frame=self.frames[i]
            compare(frame["external"],expected,f"{i}/{local}/{t}")
            rows=get_weights(frame["geometry"],frame["features"])
            result["step"]["q019"]=rows
            q019.extend(rows)
            super().emit_step(kind,env_id,episode,seed,result,counts)
            if i==4 and (self.env_steps in (5,25,50) or self.env_steps%100==0):
                print_record(group=name, steps=self.env_steps, version=self.updates,
                             elapsed=perf_counter()-started,bytes=self.buffer.bytes)

        def run_batch(self):
            """核对生产回放更新边界和两类计数。"""
            n=self.updates+1
            row=check_batch(self,path,self.updates,2000+5*n,*self.calls)
            assert self.buffer.slot_count==self.env_steps==2000+5*n
            assert self.local_episodes==[2]*5 and self.episodes==list(range(10,15))
            torch.save(capture(self),path/f"boundary{n}.pt")
            if n==3:
                assert self.ref.read(1)==b""
                self.ref.close()
            return row

        def save_checkpoint(self, target, *sizes):
            """完成写盘后检查末批独立读回。"""
            super().save_checkpoint(target,*sizes)
            if self.updates==3:
                check_checkpoint(self,target)
                assert self.env_steps==2015
                print_record(result="PASS", group=name, steps=self.env_steps, batches=self.updates,
                             added=2015-2005*self.offset, actor=self.calls[0].call_count,
                             critic=self.calls[1].call_count, norm=self.calls[2].call_count,
                             sync=self.calls[3].call_count, invalid=0, checkpoint="CPU exact",
                             q019=summarize_weights(q019), elapsed=perf_counter()-started,
                             **self.measure_memory())

    with patch.object(online,"OnlineRunner",CheckedRunner), patch.object(online,"parse_options",options):
        online.main()


def load(path):
    """只读本次验收的 CPU 副本。"""
    import torch
    return torch.load(path,map_location="cpu",weights_only=False)


def capture(runner):
    """保留批末模型、采样副本、优化器、在写轨迹和各随机状态。"""
    import torch
    result = dict(steps=vars(runner.train_steps),update=runner.updates,frames=runner.frames,
                  local=runner.local_episodes,episodes=runner.episodes,seeds=runner.env_seeds,
                  next_id=runner.next_episode,completed=runner.completed_episodes,
                  actions=runner.episode_actions,generators=[g.get_state() for g in runner.generators],
                  cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(runner.trainer.device),
                  numpy=runner.rng.bit_generator.state,offsets=runner.buffer.offsets,
                  writing=[runner.buffer.read(k,0,len(o)-1) for k,o in runner.buffer.offsets.items() if k>=10],
                  norm=runner.trainer.value_normalizer.state_dict())
    for key in runner.modules:
        result[key]=getattr(runner.policy,key).state_dict()
        result["sampler_"+key]=getattr(runner.sampler,key).state_dict()
    for key in runner.optimizers:
        result[key]=getattr(runner.trainer,key).state_dict()
    def cpu(x):
        if torch.is_tensor(x):
            return x.detach().cpu()
        if isinstance(x,dict):
            return {k:cpu(v) for k,v in x.items()}
        if isinstance(x,list):
            return [cpu(v) for v in x]
        return x
    return cpu(result)


def check_batch(runner, path, version, total, actor, critic, norm, sync):
    """截取生产调用的真实批次，核对五轮固定数据、前向重算和反向更新。"""
    trainer = runner.trainer
    policy = runner.policy
    number = version + 1
    mean, var = (x.item() for x in trainer.value_normalizer.running_mean_var())
    update = trainer.update_heads
    fixed = {}
    layers = dict(flight=policy.actor.flight, scorer=policy.actor.scorer,
                  placement=policy.actor.placement, critic=policy.critic)
    if runner.args.observation_mode == "train":
        layers["base"] = policy.actor.base
    epochs = []
    calls = []

    from methods_v2.learning.distributions import FixedNormal
    from experiments_v2.checks.streams import check_terms
    rsample = FixedNormal.rsample
    evaluate = policy.evaluate_heads
    logged = {}
    times = []

    def record_sample(dist):
        z=rsample(dist)
        logged.update(z=z.detach(),std=dist.stddev.detach())
        return z

    def record_heads(data,chunk):
        for head,part,logs,h in evaluate(data,chunk):
            logged.setdefault(head,[]).append((logs.detach(),h.detach()))
            yield head,part,logs,h

    def inspect(batch):
        epoch = len(epochs) + 1
        prior = version - runner.offset
        assert runner.env_steps == total and norm.call_count == prior+1 and sync.call_count == prior
        assert actor.call_count == critic.call_count == 5*prior + epoch - 1
        if epoch == 1:
            check_sync(runner)
            check_adam(runner, version*5)
            torch.save(dict(batch={k: v.cpu() for k, v in batch.items()}, mean=mean, variance=var),
                       path / f"batch{number}.pt")
            assert all(torch.isfinite(x).all() for x in batch.values())
            assert len(batch["states"]) == 640
            assert torch.equal(batch["version"], torch.zeros_like(batch["version"]))
            print_record(batch=number, steps=total, before=actor.call_count, mean=mean, variance=var,
                         **check_gae(batch, runner, version, mean, var))
            for key in ("flight_log_probs", "placement_log_probs", "value_preds", "old_values",
                        "returns", "advantages", "flight_advantages", "placement_advantages"):
                fixed[key] = batch[key].clone()
        assert torch.equal(norm.call_args.args[0], batch["returns"])
        before = {key: torch.nn.utils.parameters_to_vector(layer.parameters()).detach()
                  for key, layer in layers.items()}
        calls.clear()
        torch.save((torch.get_rng_state(),torch.cuda.get_rng_state()), path / f"rng{number}_{epoch}.pt")
        logged.clear()
        torch.cuda.synchronize()
        started=perf_counter()
        row = update(batch)
        torch.cuda.synchronize()
        times.append(perf_counter()-started)
        logged["norm"]=trainer.value_normalizer.running_mean_var()
        evidence=check_terms(batch,logged,row,runner.args.placement_average)
        np.savez(path/f"heads{number}_{epoch}.npz",**evidence)
        assert calls.count("critic") == calls.count("flight") == 1
        assert calls.count("placement") == (len(batch["owners"])-1)//trainer.placement_chunk_size + 1
        assert all(torch.equal(batch[k], v) for k, v in fixed.items())
        assert row["value_count"] == len(batch["states"]) and row["flight_count"] == 5*len(batch["states"])
        assert row["placement_count"] == len(batch["owners"])
        if epoch == 1 and version == 0:
            assert max(row["flight_ratio_error"], row["placement_ratio_error"]) < 1e-5, row
        if "base" in layers:
            assert row["flight_shared_norm"] > 0 and row["placement_shared_norm"] > 0
        changes = {key: (torch.nn.utils.parameters_to_vector(layer.parameters()).detach() - before[key]).norm().item()
                   for key, layer in layers.items()}
        assert min(changes.values()) > 0, changes
        assert actor.call_count == critic.call_count == 5*prior + epoch
        check_adam(runner, 5*version+epoch)
        print_record(batch=number, epoch=epoch, actor=actor.call_count, critic=critic.call_count,
                     norm=norm.call_count, changes=changes, **row)
        epochs.append(row)
        return row

    def record_layer(name, output):
        calls.append(name)
        if name=="critic":
            logged["value"]=output.detach()
        if name=="placement":
            logged.setdefault("prob",[]).append(output.probs.detach())

    hooks = [layers[k].register_forward_hook(lambda m, x, y, key=k: record_layer(key,y))
             for k in ("critic", "flight", "placement")]
    try:
        with patch.object(trainer, "update_heads", inspect), patch.object(
                FixedNormal, "rsample", record_sample), patch.object(policy,"evaluate_heads",record_heads):
            row = ProductionRunner.run_batch(runner)
    finally:
        for hook in hooks:
            hook.remove()
    assert row["epochs"] == epochs and len(epochs) == 5
    assert row["policy_version"] == version and runner.updates == number
    assert sync.call_count == norm.call_count == number-runner.offset
    check_sync(runner)
    print_record(batch=number, steps=total, sync=sync.call_count, sampling_s=row["sampling_s"],
                 learning_s=row["learning_s"], peak_mb=torch.cuda.max_memory_allocated()/2**20,
                 optimization_s=sum(times),epoch_s=times,read_s=row["read_s"],write_s=row["write_s"],
                 packing_s=row["packing_s"],segments=row["segments"],bytes=runner.buffer.bytes,
                 **runner.measure_memory())
    return row


def main():
    """按命令执行定向核对或单组有限更新。"""
    global np, torch
    import numpy as np
    import torch
    from environment_v2.settings import load_settings
    from experiments_v2.runs import worker
    from methods_v2.learning import mappo
    from methods_v2.mappo import buffer, policy

    assert __debug__ and torch.is_grad_enabled() and torch.cuda.is_available()
    paths = [m.__file__ for m in (online, worker, mappo, buffer, policy, sys.modules["environment_v2.settings"])]
    assert all(Path(p).resolve().is_relative_to(ROOT) for p in paths)
    settings = load_settings(ROOT / "config")
    assert (settings.region.side_length_m, settings.channel.min_received_power_dbm,
            settings.scheduling.episode_slots) == (800, -80, 200)
    print_record(pid=os.getpid(), root=str(ROOT), python=sys.executable, torch=torch.__version__,
                 gpu=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name(),
                 imports=paths, assertions=__debug__, settings=str(settings))
    name, out = sys.argv[1:3]
    sys.argv = [sys.argv[0], *sys.argv[3:]]
    if name == "direct":
        check_losses(settings, Path(out))
        print_record(result="PASS", test=name, updates=0)
    else:
        check_group(name, Path(out))


if __name__ == "__main__":
    main()

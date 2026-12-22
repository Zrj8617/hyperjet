"""持久 Pipe 环境、改派版磁盘回放与历史回放入口。"""

import os
# CUDA 矩阵运算与同一观测行的重复梯度累加须可跨进程复现。
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import gzip
import atexit
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
from shutil import copyfile, copyfileobj
import signal
import sys
from time import perf_counter
import tomllib

ROOT = Path(__file__).resolve().parent.parent / "env"
sys.path.insert(0,str(ROOT))

from experiments_v2.runs.metrics import StepCounts
from methods_v2.mappo.reward import REWARD_MODES


def load_runtime():
    """只在父进程载入 PyTorch 和学习模块。"""
    global np, torch, Policy, MAPPO, DiskReplay, ReplayBuffer, summarize, train
    import numpy as np
    import torch
    from methods_v2.mappo.policy import Policy
    from methods_v2.learning.mappo import MAPPO
    from methods_v2.mappo.replay import DiskReplay, ReplayBuffer
    from experiments_v2.runs.metrics import summarize
    from experiments_v2.runs import train


def build_args(device=None, method_config=None, **overrides):
    """从现有方法配置读取全部参数，再应用显式覆盖。"""
    load_runtime()
    from methods_v2.mappo.policy import checkpoint_args
    with Path(method_config or ROOT/"config/methods/mappo.toml").open("rb") as stream:
        values = tomllib.load(stream)
    defaults = dict(num_envs=5, buffer_capacity=10000, batch_size=5, sequence_length=128,
                    ppo_epoch=1, total_cycles=1, eval_every=1, checkpoint_every=0, tf32=False)
    for key,value in defaults.items(): values.setdefault(key,value)
    if overrides.get("reward_mode", values.get("reward_mode")) != "v1":
        if method_config is None or Path(method_config).resolve() == (ROOT/"config/methods/mappo.toml").resolve():
            values["ppo_epoch"] = 1
    values.update(overrides)
    if device is not None: values["device"] = device
    values.setdefault("num_mini_batch",1)
    values["training_threads"] = 1
    return checkpoint_args(values)


class OnlineRunner:
    """父进程持有模型，固定 worker 仅执行环境与特征计算。"""

    def __init__(self, settings, args, emit, parallel=True, checkpoint=None, pool_dir=None):
        """创建固定 Pipe worker，初始化全局单调回合号。"""
        self.episode_slots = episode_slots = settings.scheduling.episode_slots
        if not 1 <= args.sequence_length <= episode_slots:
            raise ValueError("片段长度必须介于1和episode的时隙数之间")
        if args.reward_mode == "v1":
            if args.num_mini_batch != 1:
                raise ValueError("双头每轮只更新一次整批")
            if args.buffer_capacity < args.num_envs * episode_slots:
                raise ValueError("池容量不足以保存各环境的在写轨迹")
        else:
            if not 1 <= args.batch_size <= args.num_envs:
                raise ValueError("每批轨迹数不能超过预采样的环境数")
            # 新一批轨迹达到抽样长度前，仍要保留足够的完整轨迹。
            minimum = max(args.num_envs * episode_slots,
                          args.batch_size * episode_slots + args.num_envs * (args.sequence_length - 1))
            if args.buffer_capacity < minimum:
                raise ValueError(f"缓存容量至少需要{minimum}个slot，保证每轮都有足够轨迹")
        load_runtime()
        from experiments_v2.runs.worker import Environment, serve
        torch.set_num_threads(1)
        if args.reward_mode == "v1":
            torch.use_deterministic_algorithms(True)
        torch.manual_seed(args.train_seed)
        self.settings,self.args,self.emit,self.parallel = settings,args,emit,parallel
        self.next_episode = self.completed_episodes = self.round = self.updates = 0
        self.train_steps = StepCounts()
        # 改派版每环境独立计局，全局 episode 仅用于日志和样本索引。
        self.env_seeds = None
        self.local_episodes = [-1] * args.num_envs
        self.episode_actions = [[] for _ in range(args.num_envs)]
        if args.reward_mode == "v1" and checkpoint is None:
            roots = np.random.SeedSequence(args.train_seed).spawn(args.num_envs)
            self.env_seeds = [int(root.generate_state(1, dtype=np.uint64)[0]) for root in roots]
        if checkpoint is not None:
            self.completed_episodes = checkpoint["completed_episodes"]
            self.env_seeds = checkpoint.get("env_seeds")
            self.next_episode = checkpoint["next_episode"]
            if self.env_seeds is None:
                self.next_episode -= args.num_envs
            self.train_steps = StepCounts(checkpoint["env_steps"], checkpoint["arrival_env_steps"],
                                          checkpoint["dag_arrivals"])
            self.round = self.env_steps // args.num_envs
            self.updates = checkpoint["update"]
        self.frames,self.generators,self.episodes = [],[],[]
        self.connections,self.processes,self.worker_info = [],[],[]
        self.closed = False
        atexit.register(self.close)
        if parallel:
            context = mp.get_context("spawn")
            try:
                for _ in range(args.num_envs):
                    parent,child = context.Pipe()
                    process = context.Process(target=serve,args=(child,settings,args))
                    process.start()
                    child.close()
                    self.connections.append(parent)
                    self.processes.append(process)
                self.worker_info = [connection.recv() for connection in self.connections]
                if any("error" in info for info in self.worker_info):
                    raise RuntimeError(str(self.worker_info))
            except BaseException:
                self.close()
                raise
        else:
            self.environments = [Environment(settings,args) for _ in range(args.num_envs)]
        try:
            for i in range(args.num_envs):
                saved = checkpoint["rollouts"][i] if checkpoint is not None and self.env_seeds is not None else None
                self.reset_env(i, saved)
            from methods_v2.mappo.features import FeatureBuilder
            from methods_v2.ers import ERS
            from environment_v2.simulator import Simulator
            simulator = Simulator(settings)
            builder = FeatureBuilder(settings,ERS(simulator.router,settings),args.user_info)
            self.policy = Policy(builder,args)
            with torch.random.fork_rng(devices=[]): self.sampler = Policy(builder,args)
            self.modules = ["flight_actor","placement_actor","critic"] if self.policy.separate else ["actor","critic"]
            self.trainer = MAPPO(self.policy,args)
            self.optimizers = (["flight_optimizer", "placement_optimizer"] if self.policy.separate else ["actor_optimizer"])
            self.optimizers.append("critic_optimizer")
            if checkpoint is not None:
                for name in self.modules:
                    getattr(self.policy, name).load_state_dict(checkpoint[name])
                for name in self.optimizers:
                    getattr(self.trainer, name).load_state_dict(checkpoint[name])
                self.trainer.value_normalizer.load_state_dict(checkpoint["value_normalizer"])
            self.trainer._move_models(self.trainer.device)
            self.trainer._gpu_active = self.trainer.device.type == "cuda"
            torch.backends.cuda.matmul.allow_tf32 = args.tf32
            torch.backends.cudnn.allow_tf32 = args.tf32
            if self.policy.shared:
                self.buffer = DiskReplay(pool_dir, args, episode_slots, checkpoint["pool"] if checkpoint else None)
            else:
                self.buffer = ReplayBuffer(args.buffer_capacity,args)
            self.rng = np.random.default_rng(np.random.SeedSequence([args.train_seed,701]))
            if checkpoint is not None:
                self.rng.bit_generator.state = checkpoint["numpy_rng"]
            self.sync_policy()
            if checkpoint is not None and self.policy.shared:
                torch.set_rng_state(checkpoint["torch_rng"])
                if self.trainer.device.type == "cuda":
                    torch.cuda.set_rng_state(checkpoint["cuda_rng"], self.trainer.device)
        except BaseException:
            self.close()
            raise

    def receive(self,index):
        """接收物理进程结果，向主进程转发真实异常。"""
        message = self.connections[index].recv()
        if "error" in message: raise RuntimeError(message["error"])
        return message["value"]

    @property
    def env_steps(self):
        """返回累计训练环境步，评估单独计数。"""
        return self.train_steps.env_steps

    def reset_env(self, index, saved=None):
        """按环境固定种子和局号重置，续训时还原当前局已执行的动作。"""
        if saved is None:
            episode = self.next_episode
            self.next_episode += 1
            self.local_episodes[index] += 1
            self.episode_actions[index] = []
        else:
            episode = saved["episode"]
            self.local_episodes[index] = saved["local_episode"]
            self.episode_actions[index] = list(saved["actions"])
        if self.env_seeds is None:
            seed, number = self.args.train_seed, episode
        else:
            seed, number = self.env_seeds[index], self.local_episodes[index]
        payload = (seed, number, self.episode_actions[index])
        if self.parallel:
            self.connections[index].send(("reset", payload))
            frame = self.receive(index)
        else:
            frame = self.environments[index].reset(*payload)
        generator = torch.Generator()
        if saved is None:
            action_seed = np.random.SeedSequence([seed, number]).generate_state(1, dtype=np.uint64)[0]
            generator.manual_seed(int(action_seed))
        else:
            generator.set_state(saved["action_rng"])
        for values,value in ((self.frames,frame),(self.episodes,episode),
                             (self.generators,generator)):
            if index == len(values): values.append(value)
            else: values[index] = value

    def sync_policy(self):
        """同步采样参数，不搬移训练模型及Adam。"""
        for name in self.modules:
            getattr(self.sampler,name).load_state_dict({k:v.detach().cpu() for k,v in getattr(self.policy,name).state_dict().items()})
            getattr(self.sampler,name).eval()

    def prefill(self):
        """按初始策略采集完整轨迹，预采只入池。"""
        if self.policy.shared:
            started = perf_counter()
            action = environment = writing = 0.
            for _ in range(self.round, self.args.initial_episodes * self.episode_slots):
                timing = self.step(learn=False)
                action += timing["action_s"]
                environment += timing["environment_s"]
                writing += timing["write_s"]
            self.emit(dict(kind="prefill", update=self.updates, **asdict(self.train_steps),
                           buffer_slots=self.buffer.slot_count, buffer_bytes=self.buffer.bytes,
                           action_s=action, environment_s=environment, write_s=writing,
                           elapsed_s=perf_counter()-started))
            return
        slots = self.episode_slots
        for _ in range(self.round % slots, slots):
            self.step(learn=False)

    def run_batch(self):
        """各环境追加一步后抽一批，固定样本完成多轮更新再同步采样副本。"""
        timing = self.step(learn=False)
        version = self.updates
        batch, stats = self.buffer.sample(self.args.batch_size, self.rng, version)
        before = perf_counter()
        epochs = self.trainer.train_replay(batch)
        learned = perf_counter()
        self.updates += 1
        self.sync_policy()
        size = len(batch["states"])
        row = dict(kind="update", update=self.updates, policy_version=version,
                   added_slots=self.args.num_envs, sampled_slots=size, sampled_total=self.updates*size,
                   actor_steps=self.updates*len(epochs), critic_steps=self.updates*len(epochs),
                   buffer_slots=self.buffer.slot_count, buffer_bytes=self.buffer.bytes,
                   retired_slots=self.buffer.retired_count, **asdict(self.train_steps),
                   completed_episodes=self.completed_episodes, epochs=epochs,
                   learning_s=learned-before, transfer_s=self.trainer.replay_transfer_s,
                   sync_s=perf_counter()-learned, **timing, **stats)
        self.emit(row)
        return row

    def step(self,learn=True):
        """双头按批学习，采样时每次并行推进一个时隙。"""
        if learn and self.policy.shared:
            return self.run_batch()
        started = perf_counter()
        timing = dict(action_s=0.,environment_s=0.,packing_s=0.,learning_s=0.,sync_s=0.)
        samples,actions = [],[]
        before = perf_counter()
        for frame,generator in zip(self.frames,self.generators):
            action,sample,_ = self.sampler.act(frame["features"],generator,**frame["inputs"])
            samples.append(sample)
            actions.append(action)
        timing["action_s"] = perf_counter()-before
        before = perf_counter()
        if self.parallel:
            for connection,action in zip(self.connections,actions): connection.send(("step",action))
            results = [self.receive(i) for i in range(self.args.num_envs)]
        else:
            results = [env.step(action) for env,action in zip(self.environments,actions)]
        environment_s = perf_counter()-before
        writing = 0.
        self.last_samples,self.last_results = samples,results
        self.train_steps.add(results)
        for i,(sample,result) in enumerate(zip(samples,results)):
            following = result["frame"]
            next_state = following["features"].state if following is not None else np.zeros_like(sample["state"])
            if self.policy.shared:
                sample.update(landing=np.asarray(result["step"]["landing"]), done=result["done"],
                              reward=result["reward"], env_id=i, episode=self.episodes[i],
                              slot=result["slot"], version=self.updates)
                record = dict(sample, next_state=next_state, env_seed=self.env_seeds[i],
                              local_episode=self.local_episodes[i])
                write_start = perf_counter()
                self.buffer.append(record)
                writing += perf_counter()-write_start
            else:
                self.buffer.add(sample,result["reward"],next_state,result["done"],self.round,self.updates,
                                following["inputs"] if self.args.critic == "hgnn" and following is not None else None,
                                env_id=i,episode=self.episodes[i],slot=result["slot"])
            self.emit_step("train_step", i, self.episodes[i], self.args.train_seed, result, self.train_steps)
            if result["done"]:
                self.completed_episodes += 1
                self.emit(dict(kind="train_episode",update=self.updates,episode=self.episodes[i],
                               seed=self.args.train_seed, **asdict(self.train_steps), **result["metrics"]))
                self.reset_env(i)
            else:
                if self.env_seeds is not None:
                    self.episode_actions[i].append(actions[i])
                self.frames[i] = following
        if self.policy.shared:
            self.round += 1
            return dict(sampling_s=perf_counter()-started, action_s=timing["action_s"],
                        environment_s=environment_s, write_s=writing)
        timing["environment_s"] = perf_counter()-before
        stats,losses = {},{}
        if learn:
            before = perf_counter()
            batch,stats,_ = self.buffer.sample(self.args.batch_size,self.rng,self.round,self.updates)
            timing["packing_s"] = perf_counter()-before
            before = perf_counter()
            losses = self.trainer.train_replay(batch)
            if self.trainer.device.type == "cuda": torch.cuda.synchronize(self.trainer.device)
            timing["learning_s"] = perf_counter()-before-self.trainer.replay_transfer_s
            timing["packing_s"] += self.trainer.replay_transfer_s
            self.updates += 1
            before = perf_counter()
            self.sync_policy()
            timing["sync_s"] = perf_counter()-before
        self.round += 1
        if self.buffer.slot_count == self.buffer.capacity:
            timing.update(self.measure_memory())
        mean,variance = self.trainer.value_normalizer.running_mean_var()
        row = dict(kind="update" if losses else "prefill",update=self.updates, **asdict(self.train_steps),
                   completed_episodes=self.completed_episodes,cycle=self.updates//self.episode_slots,
                   buffer_slots=self.buffer.slot_count,buffer_bytes=self.buffer.memory_bytes(),valuenorm_mean=mean.detach().cpu().tolist(),
                   valuenorm_variance=variance.detach().cpu().tolist(),elapsed_s=perf_counter()-started,
                   **timing,**stats,**losses)
        self.emit(row)
        return row

    def measure_memory(self):
        """记录满池时主进程和worker按比例分摊的实际驻留内存。"""
        from methods_v2.learning.profiling import process_memory

        pids = [os.getpid(), *(process.pid for process in self.processes)]
        pss_kb = 0
        for pid in pids:
            with Path(f"/proc/{pid}/smaps_rollup").open(encoding="utf-8") as stream:
                pss = next(line for line in stream if line.startswith("Pss:"))
            pss_kb += int(pss.split()[1])
        return dict(full_pool_pss_mb=pss_kb / 1024, trainer_peak_rss_mb=process_memory()["peak_rss_mb"])

    def emit_step(self, kind, env_id, episode, seed, result, counts):
        """写入 worker 已结算的逐步数据及对应采样来源的计数。"""
        if kind == "train_step" and self.env_seeds is not None:
            result["step"].update(env_seed=self.env_seeds[env_id], local_episode=self.local_episodes[env_id],
                                  policy_version=self.updates)
        self.emit(dict(kind=kind, train_seed=self.args.train_seed, seed=seed, env_id=env_id,
                       episode=episode, update=self.updates,
                       **self.step_counts(kind, counts), **result["step"]))

    def step_counts(self, kind, counts):
        """评估保留训练进度坐标，并单列该次评估的环境步。"""
        values = asdict(counts)
        if kind.startswith("evaluation"):
            values["evaluation_env_steps"] = values["env_steps"]
            values["env_steps"] = self.env_steps
        return values

    def evaluate(self,episodes=None):
        """各worker用独立评估环境并行推进，训练帧及随机流保持原位。"""
        started = perf_counter()
        count = episodes or self.args.evaluation_episodes
        metrics = []
        counts = StepCounts()
        for first in range(0,count,self.args.num_envs):
            ids = list(range(first,min(first+self.args.num_envs,count)))
            frames = []
            if self.parallel:
                for i,episode in enumerate(ids): self.connections[i].send(("eval_reset",(self.args.evaluation_seed,episode)))
                frames = [self.receive(i) for i in range(len(ids))]
            else:
                from experiments_v2.runs.worker import Environment
                envs = [Environment(self.settings,self.args) for _ in ids]
                frames = [env.reset(self.args.evaluation_seed,episode) for env,episode in zip(envs,ids)]
            reports = {}
            while len(reports) < len(ids):
                active = [i for i in range(len(ids)) if i not in reports]
                actions = [self.sampler.act(frames[i]["features"],None,deterministic=True,**frames[i]["inputs"])[0] for i in active]
                if self.parallel:
                    for i,action in zip(active,actions): self.connections[i].send(("eval_step",action))
                    results = [self.receive(i) for i in active]
                else: results = [envs[i].step(action) for i,action in zip(active,actions)]
                counts.add(results)
                for i,result in zip(active,results):
                    self.emit_step("evaluation_step", i, ids[i], self.args.evaluation_seed, result, counts)
                    if result["done"]: reports[i] = result["totals"]
                    else: frames[i] = result["frame"]
            for i,episode in enumerate(ids):
                self.emit(dict(kind="evaluation_episode", update=self.updates,
                               seed=self.args.evaluation_seed, episode=episode,
                               **self.step_counts("evaluation_episode", counts), **reports[i].report()))
                metrics.append(reports[i])
        row = dict(kind="evaluation", update=self.updates,
                   **self.step_counts("evaluation", counts), **summarize(metrics))
        row["evaluation_s"] = perf_counter() - started
        self.emit(row)
        return row

    def save_checkpoint(self, path, steps_bytes=None, metrics_bytes=None):
        """保存网络、优化器与当前批末的各环境续训位置。"""
        def cpu(v):
            if torch.is_tensor(v): return v.detach().cpu()
            if isinstance(v,dict): return {k:cpu(x) for k,x in v.items()}
            if isinstance(v,list): return [cpu(x) for x in v]
            return v
        state = dict(args=vars(self.args),update=self.updates, **asdict(self.train_steps),
                     completed_episodes=self.completed_episodes,next_episode=self.next_episode,
                     checkpoint_scope="evaluation",value_normalizer=self.trainer.value_normalizer.state_dict(),
                     numpy_rng=self.rng.bit_generator.state)
        if self.env_seeds is not None:
            if self.env_steps != self.args.num_envs * (self.args.initial_episodes * self.episode_slots + self.updates):
                raise ValueError("请在当前批优化完成后保存断点")
            state.update(checkpoint_scope="replay", env_seeds=self.env_seeds, steps_bytes=steps_bytes,
                         metrics_bytes=metrics_bytes, torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(self.trainer.device) if self.trainer._gpu_active else None,
                         pool=self.buffer.snapshot(path.parent / f"pool_{self.updates:06d}"),
                         rollouts=[dict(episode=self.episodes[i], local_episode=self.local_episodes[i],
                                        actions=self.episode_actions[i], action_rng=g.get_state())
                                   for i, g in enumerate(self.generators)])
        for name in self.modules: state[name] = getattr(self.policy,name).state_dict()
        for name in self.optimizers: state[name] = getattr(self.trainer,name).state_dict()
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(cpu(state), temporary)
        temporary.replace(path)

    def close(self):
        """正常关闭或异常退出时回收本入口创建的全部worker。"""
        if self.closed: return
        self.closed = True
        for connection in self.connections:
            try: connection.send(("close",None))
            except (BrokenPipeError,EOFError,OSError): pass
        for process in self.processes:
            process.join(3)
            if process.is_alive(): process.terminate()
        for process in self.processes: process.join()
        for connection in self.connections: connection.close()
        atexit.unregister(self.close)


def parse_options():
    """自动提供全部方法TOML键和在线参数的CLI覆盖。"""
    initial = argparse.ArgumentParser(add_help=False)
    initial.add_argument("--method-config", type=Path)
    initial.add_argument("--resume", type=Path, help="从训练断点恢复，旧版仅支持正常结束的末次断点")
    known,_ = initial.parse_known_args()
    args = build_args(method_config=known.method_config)
    checkpoint = None
    config_default = ROOT / "config"
    method_config = known.method_config or config_default / "methods/mappo.toml"
    if known.resume is not None:
        from methods_v2.mappo.policy import checkpoint_args
        checkpoint = torch.load(known.resume, map_location="cpu", weights_only=False)
        args = checkpoint_args(vars(args) | checkpoint["args"])
        config_default = known.resume.parent.parent / "config"
        if known.method_config is None:
            method_config = config_default / "methods" / Path(args.method_config_path).name
    parser = argparse.ArgumentParser(parents=[initial])
    parser.add_argument("--config", type=Path, default=config_default)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,dest="train_seed")
    parser.add_argument("--ppo-epochs",type=int,dest="ppo_epoch")
    for key,value in vars(args).items():
        if isinstance(value,dict): continue
        option = "--"+key.replace("_","-")
        parser.add_argument(option,dest=key,default=argparse.SUPPRESS,
                            **({"action":argparse.BooleanOptionalAction} if isinstance(value,bool) else {"type":type(value)}))
    parser.add_argument("--env-set",action="append",default=[],help="覆盖环境字段，如user.arrival_probability=0.24")
    parser.add_argument("--set",action="append",default=[],help="覆盖嵌套TOML字段，如hypergraph.hyperedges.partition=false")
    options = parser.parse_args()
    values = vars(options).copy()
    config,output = values.pop("config"),values.pop("output")
    values.pop("method_config")
    resume = values.pop("resume")
    nested = values.pop("set")
    environment_overrides = values.pop("env_set")
    args.environment_overrides = environment_overrides or getattr(args, "environment_overrides", [])
    args.method_config_path = str(method_config)
    vars(args).update({k:v for k,v in values.items() if v is not None})
    if args.reward_mode not in REWARD_MODES:
        parser.error(f"reward_mode 必须为 {REWARD_MODES} 之一")
    for assignment in nested:
        name,text = assignment.split("=",1)
        target = vars(args)
        parts = name.split(".")
        for part in parts[:-1]: target = target[part]
        target[parts[-1]] = tomllib.loads("value="+text)["value"]
    if min(args.num_envs,args.ppo_epoch,args.total_cycles) < 1 or args.eval_every < 0:
        parser.error("在线规模和训练周期须为正，评估间隔为零时关闭评估")
    if args.checkpoint_every < 0:
        parser.error("checkpoint间隔不能为负数")
    return config, output, args, resume, checkpoint


def copy_checkpoint(source, target):
    """替换一个保留副本，写入完成前继续保留旧文件。"""
    temporary = target.with_suffix(".tmp")
    copyfile(source, temporary)
    temporary.replace(target)


def copy_history(resume, checkpoint, metrics, steps):
    """只复制截至所选断点的指标和逐步记录。"""
    parent = resume.parent.parent
    best = None
    if checkpoint.get("checkpoint_scope") == "replay":
        for name, target in (("metrics", metrics), ("steps", steps)):
            limit = checkpoint[name + "_bytes"]
            source = parent / (name + ".jsonl")
            if name == "steps" and not source.exists():
                previous = gzip.open(source.with_suffix(".jsonl.gz"), "rb")
            else:
                previous = source.open("rb")
            with previous:
                while limit:
                    block = previous.read(min(limit, 1024 * 1024))
                    if not block:
                        raise ValueError(f"{name} 日志短于断点记录")
                    target.buffer.write(block)
                    limit -= len(block)
            target.flush()
        history = Path(metrics.name)
    else:
        history = parent / "metrics.jsonl"
        with history.open(encoding="utf-8") as previous:
            for line in previous:
                metrics.write(line)
        row = json.loads(line)
        if (row["kind"], row["update"], row["env_steps"]) != (
            "run_timing", checkpoint["update"], checkpoint["env_steps"]
        ):
            raise ValueError("续跑需要原运行正常结束后的末次checkpoint")
        with (parent / "steps.jsonl").open(encoding="utf-8") as previous:
            copyfileobj(previous, steps)
    with history.open(encoding="utf-8") as previous:
        for line in previous:
            row = json.loads(line)
            if row["kind"] == "evaluation" and (best is None or row["episode_return"] > best["episode_return"]):
                best = row
    return best


def main():
    """改派版按采样批计数，历史回放按原周期计数。"""
    started = perf_counter()
    config, output, args, resume, checkpoint = parse_options()
    from environment_v2.settings import load_settings
    from dataclasses import replace
    settings = load_settings(config)
    for assignment in args.environment_overrides:
        field,text = assignment.split("=",1)
        section,key = field.split(".",1)
        settings = settings._replace(**{section:replace(getattr(settings,section),**{key:tomllib.loads("value="+text)["value"]})})
    shared = args.reward_mode == "v1"
    args.prefill_steps = settings.scheduling.episode_slots * (args.initial_episodes if shared else 1)
    args.update_every = 1
    if shared:
        args.record_weights = True
    if checkpoint is not None:
        if checkpoint["args"]["train_seed"] != args.train_seed:
            raise ValueError("续跑须沿用原训练种子")
        if (checkpoint["args"]["num_envs"], checkpoint["args"]["prefill_steps"]) != (
            args.num_envs, args.prefill_steps,
        ):
            raise ValueError("续跑须沿用 checkpoint 的环境数和整回合长度")
        if checkpoint.get("env_seeds") is None and checkpoint["env_steps"] % (args.num_envs * args.prefill_steps):
            raise ValueError("续跑须从完整回合边界开始")
        args.resume_checkpoint = str(resume)
        args.start_update = checkpoint["update"]
        args.start_env_steps = checkpoint["env_steps"]
    output.mkdir(parents=True,exist_ok=True)
    seed = output/f"seed{args.train_seed}"
    seed.mkdir(exist_ok=False)
    def save_config(target):
        """保存该seed实际解析配置，组配置保留首个seed来源。"""
        train.copy_config(config,Path(args.method_config_path),target,args)
        for section in settings._fields:
            values = asdict(getattr(settings,section))
            (target/"config"/(section+".toml")).write_text("["+section+"]\n"+"\n".join(
                key+" = "+train.toml_value(value) for key,value in values.items() if value is not None)+"\n",encoding="utf-8")
        lines = []
        def write_table(table, prefix=""):
            for key,value in table.items():
                if not isinstance(value,dict): lines.append(key+" = "+json.dumps(value))
            for key,value in table.items():
                if isinstance(value,dict):
                    section = prefix+"."+key if prefix else key
                    lines.append("["+section+"]")
                    write_table(value,section)
        write_table(vars(args))
        (target/"config/methods"/Path(args.method_config_path).name).write_text("\n".join(lines)+"\n",encoding="utf-8")
        (target/"config/online.json").write_text(json.dumps(vars(args),indent=2),encoding="utf-8")
    if not (output/"config").exists(): save_config(output)
    save_config(seed)
    runner = None
    try:
        with (seed/"metrics.jsonl").open("w",encoding="utf-8",buffering=1) as stream, \
                gzip.open(seed/"steps.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as steps:
            def emit(row):
                if shared and row["kind"] == "train_step":
                    from experiments_v2.runs.metrics import get_weights
                    frame = runner.frames[row["env_id"]]
                    row["q019"] = get_weights(frame["geometry"], frame["features"])
                if shared and row["kind"] == "update":
                    row["flight_log_std"] = [runner.sampler.actor.flight.log_std.detach().tolist()]
                target = steps if row["kind"] in ("train_step","evaluation_step") else stream
                target.write(json.dumps(row,allow_nan=False)+"\n")
                if row["kind"] in ("train_episode","evaluation_episode"):
                    steps.flush()
            best_return = float("-inf")
            checkpoints = seed / "checkpoints"
            latest = checkpoints / "latest.pt"
            best_path = checkpoints / "best.pt"
            cycle_slots = 1 if shared else args.prefill_steps
            snapshot_steps = args.checkpoint_every if shared else args.checkpoint_every * cycle_slots * args.num_envs
            if checkpoint is not None:
                history_best = copy_history(resume, checkpoint, stream, steps)
                if snapshot_steps:
                    checkpoints.mkdir()
                    copy_checkpoint(resume, latest)
                    if (checkpoint["update"] if shared else checkpoint["env_steps"]) % snapshot_steps == 0:
                        copy_checkpoint(resume, checkpoints / f"checkpoint_{checkpoint['update']:06d}.pt")
                if history_best is not None and snapshot_steps:
                    best_update = history_best["update"]
                    source_best = resume.parent / f"checkpoint_{best_update:06d}.pt"
                    if best_update == checkpoint["update"]:
                        source_best = resume
                    elif not source_best.exists():
                        source_best = resume.parent / "best.pt"
                    # 从早期编号断点恢复时，原目录的 best 可能来自未来。
                    best_return = history_best["episode_return"]
                    if source_best.exists() and (source_best.name != "best.pt" or torch.load(
                            source_best, map_location="cpu", weights_only=False)["update"] == best_update):
                        copy_checkpoint(source_best, best_path)
                    else:
                        print("原目录未保留此前最佳权重，超过历史最佳回报时再保存 best.pt")
            emit(dict(kind="configuration",**vars(args)))
            runner = OnlineRunner(settings, args, emit, checkpoint=checkpoint, pool_dir=seed / "replay")
            if shared:
                modules = ("experiments_v2.runs.worker", "methods_v2.mappo.policy", "methods_v2.mappo.replay",
                           "methods_v2.learning.mappo", "environment_v2.settings")
                print(json.dumps(dict(pid=os.getpid(), python=sys.executable, entry=__file__,
                                      imports=[sys.modules[m].__file__ for m in modules],
                                      gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
                                      actor=str(next(runner.policy.actor.parameters()).device),
                                      critic=str(next(runner.policy.critic.parameters()).device),
                                      sampler=str(next(runner.sampler.actor.parameters()).device),
                                      norm=str(next(runner.trainer.value_normalizer.parameters()).device),
                                      replay=str(runner.buffer.directory))), flush=True)
            start_update, start_env_steps = runner.updates, runner.env_steps
            (output/"workers.json").write_text(json.dumps(runner.worker_info,indent=2))
            def interrupted(signum,frame): raise KeyboardInterrupt
            signal.signal(signal.SIGTERM,interrupted)
            before = perf_counter()
            if not shared or checkpoint is None:
                runner.prefill()
            prefill_s = training_s = perf_counter() - before
            evaluation_s = 0.
            for index in range(args.total_cycles * cycle_slots):
                before = perf_counter()
                runner.step()
                training_s += perf_counter() - before
                final = index + 1 == args.total_cycles * cycle_slots
                evaluate = args.eval_every and (final or runner.updates % (args.eval_every * cycle_slots) == 0)
                save = snapshot_steps and (runner.updates if shared else runner.env_steps) % snapshot_steps == 0
                improved = False
                if evaluate:
                    row = runner.evaluate()
                    evaluation_s += row["evaluation_s"]
                    improved = row["episode_return"] > best_return
                    best_return = max(best_return, row["episode_return"])
                if save or (evaluate and not shared):
                    numbered = checkpoints / f"checkpoint_{runner.updates:06d}.pt"
                    steps.flush()
                    stream.flush()
                    runner.save_checkpoint(numbered, steps.buffer.tell(), stream.buffer.tell())
                    if snapshot_steps:
                        copy_checkpoint(numbered, latest)
                        if improved:
                            copy_checkpoint(numbered, best_path)
                elif shared and improved:
                    checkpoints.mkdir(exist_ok=True)
                    torch.save(dict(update=runner.updates, args=vars(args),
                                    actor=train.tensor_state(train.numpy_state(runner.policy.actor)),
                                    critic=train.tensor_state(train.numpy_state(runner.policy.critic))), best_path)
            total_s = perf_counter() - started
            emit(dict(kind="run_timing", update=runner.updates, **asdict(runner.train_steps),
                      start_update=start_update, start_env_steps=start_env_steps,
                      total_s=total_s, training_s=training_s, prefill_s=prefill_s,
                      evaluation_s=evaluation_s, overhead_s=total_s-training_s-evaluation_s))
    finally:
        if runner is not None: runner.close()
    train.write_summary(output.name,"online",output)


if __name__ == "__main__":
    main()

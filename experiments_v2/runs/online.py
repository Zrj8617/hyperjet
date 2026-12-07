"""配置驱动的持久 Pipe 环境与近期回放训练入口。"""

import os
for _name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import atexit
import json
import multiprocessing as mp
from pathlib import Path
from shutil import copyfile, copyfileobj
import signal
import sys
from time import perf_counter
import tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def load_runtime():
    """只在父进程载入 PyTorch 和学习模块。"""
    global np, torch, Policy, MAPPO, ReplayBuffer, summarize, train
    import numpy as np
    import torch
    from methods_v2.mappo.policy import Policy
    from methods_v2.learning.mappo import MAPPO
    from methods_v2.mappo.replay import ReplayBuffer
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
    if method_config is None or Path(method_config).resolve() == (ROOT/"config/methods/mappo.toml").resolve():
        values["ppo_epoch"] = 1
    values.update(overrides)
    if device is not None: values["device"] = device
    values.setdefault("num_mini_batch",1)
    values["training_threads"] = 1
    return checkpoint_args(values)


class OnlineRunner:
    """父进程持有模型，固定 worker 仅执行环境与特征计算。"""

    def __init__(self, settings, args, emit, parallel=True, checkpoint=None):
        """创建固定 Pipe worker，初始化全局单调回合号。"""
        episode_slots = settings.scheduling.arrival_slots
        if not 1 <= args.sequence_length <= episode_slots:
            raise ValueError("片段长度必须介于1和episode的时隙数之间")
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
        torch.manual_seed(args.train_seed)
        self.settings,self.args,self.emit,self.parallel = settings,args,emit,parallel
        self.next_episode = self.completed_episodes = self.env_steps = self.round = self.updates = 0
        if checkpoint is not None:
            self.completed_episodes = checkpoint["completed_episodes"]
            self.next_episode = checkpoint["next_episode"] - args.num_envs
            self.env_steps = checkpoint["env_steps"]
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
            for i in range(args.num_envs): self.reset_env(i)
            from methods_v2.mappo.features import FeatureBuilder
            from methods_v2.ers import ERS
            from environment_v2.simulator import Simulator
            simulator = Simulator(settings)
            builder = FeatureBuilder(settings,ERS(simulator.router,settings),args.user_info)
            self.policy = Policy(builder,args)
            with torch.random.fork_rng(devices=[]): self.sampler = Policy(builder,args)
            self.modules = ["flight_actor","placement_actor","critic"] if self.policy.joint else ["actor","critic"]
            self.trainer = MAPPO(self.policy,args)
            self.optimizers = (["flight_optimizer", "placement_optimizer"] if self.policy.joint else ["actor_optimizer"])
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
            self.buffer = ReplayBuffer(args.buffer_capacity,args)
            self.rng = np.random.default_rng(np.random.SeedSequence([args.train_seed,701]))
            if checkpoint is not None:
                self.rng.bit_generator.state = checkpoint["numpy_rng"]
            self.sync_policy()
        except BaseException:
            self.close()
            raise

    def receive(self,index):
        """接收物理进程结果，向主进程转发真实异常。"""
        message = self.connections[index].recv()
        if "error" in message: raise RuntimeError(message["error"])
        return message["value"]

    def reset_env(self,index):
        """仅重置对应环境，分配全局唯一episode。"""
        episode = self.next_episode
        self.next_episode += 1
        if self.parallel:
            self.connections[index].send(("reset",(self.args.train_seed,episode)))
            frame = self.receive(index)
        else:
            frame = self.environments[index].reset(self.args.train_seed,episode)
        seed = np.random.SeedSequence([self.args.train_seed,episode]).generate_state(1,dtype=np.uint64)[0]
        for values,value in ((self.frames,frame),(self.episodes,episode),
                             (self.generators,torch.Generator().manual_seed(int(seed)))):
            if index == len(values): values.append(value)
            else: values[index] = value

    def sync_policy(self):
        """同步采样参数，不搬移训练模型及Adam。"""
        for name in self.modules:
            getattr(self.sampler,name).load_state_dict({k:v.detach().cpu() for k,v in getattr(self.policy,name).state_dict().items()})
            getattr(self.sampler,name).eval()

    def prefill(self):
        """收完当前回合的剩余时隙，期间不更新参数。"""
        slots = self.settings.scheduling.arrival_slots
        for _ in range(self.round % slots, slots):
            self.step(learn=False)

    def step(self,learn=True):
        """同版策略生成各环境动作，再并行推进并抽批训练。"""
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
        self.last_samples,self.last_results = samples,results
        for i,(sample,result) in enumerate(zip(samples,results)):
            following = result["frame"]
            next_state = following["features"].state if following is not None else np.zeros_like(sample["state"])
            self.buffer.add(sample,result["reward"],next_state,result["done"],self.round,self.updates,
                            following["inputs"] if self.args.critic == "hgnn" and following is not None else None,
                            env_id=i,episode=self.episodes[i],slot=result["slot"])
            self.emit_step("train_step",i,self.episodes[i],self.args.train_seed,result,
                           self.env_steps+self.args.num_envs)
            if result["done"]:
                self.completed_episodes += 1
                self.emit(dict(kind="train_episode",update=self.updates,episode=self.episodes[i],
                               seed=self.args.train_seed,env_steps=self.env_steps+self.args.num_envs,**result["metrics"]))
                self.reset_env(i)
            else: self.frames[i] = following
        timing["environment_s"] = perf_counter()-before
        self.env_steps += self.args.num_envs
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
        row = dict(kind="update" if losses else "prefill",update=self.updates,env_steps=self.env_steps,
                   completed_episodes=self.completed_episodes,cycle=self.updates//self.settings.scheduling.arrival_slots,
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

    def emit_step(self, kind, env_id, episode, seed, result, env_steps):
        """记录即时奖励及加权惩罚，slot从0计数，env_steps是累计训练交互数。"""
        self.emit(dict(kind=kind,train_seed=self.args.train_seed,seed=seed,env_id=env_id,
                       episode=episode,slot=result["slot"],env_steps=env_steps,
                       update=self.updates,reward=result["reward"],done=result["done"],
                       delay_penalty=result["delay_penalty"],energy_penalty=result["energy_penalty"]))

    def evaluate(self,episodes=None):
        """各worker用独立评估环境并行推进，训练帧及随机流保持原位。"""
        started = perf_counter()
        count = episodes or self.args.evaluation_episodes
        metrics = []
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
                for i,result in zip(active,results):
                    self.emit_step("evaluation_step",i,ids[i],self.args.evaluation_seed,result,self.env_steps)
                    if result["done"]: reports[i] = result["totals"]
                    else: frames[i] = result["frame"]
            for i,episode in enumerate(ids):
                self.emit(dict(kind="evaluation_episode",update=self.updates,env_steps=self.env_steps,
                               seed=self.args.evaluation_seed,episode=episode,**reports[i].report()))
                metrics.append(reports[i])
        row = dict(kind="evaluation", update=self.updates, env_steps=self.env_steps, **summarize(metrics))
        row["evaluation_s"] = perf_counter() - started
        self.emit(row)
        return row

    def save_checkpoint(self,path):
        """保存与现有评估器相同的网络键和完整解析配置。"""
        def cpu(v):
            if torch.is_tensor(v): return v.detach().cpu()
            if isinstance(v,dict): return {k:cpu(x) for k,x in v.items()}
            if isinstance(v,list): return [cpu(x) for x in v]
            return v
        state = dict(args=vars(self.args),update=self.updates,env_steps=self.env_steps,
                     completed_episodes=self.completed_episodes,next_episode=self.next_episode,
                     checkpoint_scope="evaluation",value_normalizer=self.trainer.value_normalizer.state_dict(),
                     numpy_rng=self.rng.bit_generator.state)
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
    initial.add_argument("--resume", type=Path, help="从已完成运行的末次checkpoint恢复并重建回放池")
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
    args.environment_overrides = environment_overrides
    args.method_config_path = str(method_config)
    vars(args).update({k:v for k,v in values.items() if v is not None})
    for assignment in nested:
        name,text = assignment.split("=",1)
        target = vars(args)
        parts = name.split(".")
        for part in parts[:-1]: target = target[part]
        target[parts[-1]] = tomllib.loads("value="+text)["value"]
    if min(args.num_envs,args.ppo_epoch,args.eval_every,args.total_cycles) < 1:
        parser.error("在线规模、训练周期和评估间隔必须为正数")
    if args.checkpoint_every < 0:
        parser.error("checkpoint间隔不能为负数")
    return config, output, args, resume, checkpoint


def copy_checkpoint(source, target):
    """替换一个保留副本，写入完成前继续保留旧文件。"""
    temporary = target.with_suffix(".tmp")
    copyfile(source, temporary)
    temporary.replace(target)


def copy_history(resume, checkpoint, metrics, steps):
    """将已完成来源的逐步和汇总日志接到新运行前面。"""
    parent = resume.parent.parent
    best = None
    with (parent / "metrics.jsonl").open(encoding="utf-8") as previous:
        row = {}
        for line in previous:
            row = json.loads(line)
            if row["kind"] == "evaluation" and (best is None or row["episode_return"] > best["episode_return"]):
                best = row
        if (row.get("kind"), row.get("update"), row.get("env_steps")) != (
            "run_timing", checkpoint["update"], checkpoint["env_steps"]
        ):
            raise ValueError("续跑需要原运行正常结束后的末次checkpoint")
        previous.seek(0)
        copyfileobj(previous, metrics)
    with (parent / "steps.jsonl").open(encoding="utf-8") as previous:
        copyfileobj(previous, steps)
    return best


def main():
    """先预采样一个回合，再按训练周期更新和评估。"""
    started = perf_counter()
    config, output, args, resume, checkpoint = parse_options()
    from environment_v2.settings import load_settings
    from dataclasses import replace, asdict
    settings = load_settings(config)
    for assignment in args.environment_overrides:
        field,text = assignment.split("=",1)
        section,key = field.split(".",1)
        settings = settings._replace(**{section:replace(getattr(settings,section),**{key:tomllib.loads("value="+text)["value"]})})
    args.prefill_steps = settings.scheduling.arrival_slots
    args.update_every = 1
    if checkpoint is not None:
        if checkpoint["args"]["train_seed"] != args.train_seed:
            raise ValueError("续跑须沿用原训练种子")
        if checkpoint["env_steps"] % (args.num_envs * args.prefill_steps):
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
                key+" = "+train.toml_value(value) for key,value in values.items())+"\n",encoding="utf-8")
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
                (seed/"steps.jsonl").open("w",encoding="utf-8") as steps:
            def emit(row):
                target = steps if row["kind"] in ("train_step","evaluation_step") else stream
                target.write(json.dumps(row,allow_nan=False)+"\n")
                if row["kind"] in ("train_episode","evaluation_episode"):
                    steps.flush()
            best_return = float("-inf")
            checkpoints = seed / "checkpoints"
            latest = checkpoints / "latest.pt"
            best_path = checkpoints / "best.pt"
            cycle_slots = settings.scheduling.arrival_slots
            snapshot_steps = args.checkpoint_every * cycle_slots * args.num_envs
            if checkpoint is not None:
                history_best = copy_history(resume, checkpoint, stream, steps)
                if snapshot_steps:
                    checkpoints.mkdir()
                    copy_checkpoint(resume, latest)
                    source_best = resume.parent / "best.pt"
                    if not source_best.exists():
                        source_best = resume.parent / f"checkpoint_{history_best['update']:06d}.pt"
                    copy_checkpoint(source_best, best_path)
                    best_return = history_best["episode_return"]
                    if checkpoint["env_steps"] % snapshot_steps == 0:
                        copy_checkpoint(resume, checkpoints / f"checkpoint_{checkpoint['update']:06d}.pt")
            emit(dict(kind="configuration",**vars(args)))
            runner = OnlineRunner(settings, args, emit, checkpoint=checkpoint)
            start_update, start_env_steps = runner.updates, runner.env_steps
            (output/"workers.json").write_text(json.dumps(runner.worker_info,indent=2))
            def interrupted(signum,frame): raise KeyboardInterrupt
            signal.signal(signal.SIGTERM,interrupted)
            before = perf_counter()
            runner.prefill()
            prefill_s = training_s = perf_counter() - before
            evaluation_s = 0.
            last_eval = -1

            def assess():
                nonlocal evaluation_s, best_return
                row = runner.evaluate()
                evaluation_s += row["evaluation_s"]
                numbered = checkpoints / f"checkpoint_{runner.updates:06d}.pt"
                if not snapshot_steps:
                    runner.save_checkpoint(numbered)
                    return
                runner.save_checkpoint(latest)
                if row["episode_return"] > best_return:
                    copy_checkpoint(latest, best_path)
                    best_return = row["episode_return"]
                if runner.env_steps % snapshot_steps == 0:
                    copy_checkpoint(latest, numbered)

            for _ in range(args.total_cycles * cycle_slots):
                before = perf_counter()
                runner.step()
                training_s += perf_counter() - before
                if runner.updates % (args.eval_every * cycle_slots) == 0:
                    assess()
                    last_eval = runner.updates
            if runner.updates != last_eval:
                assess()
            total_s = perf_counter() - started
            emit(dict(kind="run_timing", update=runner.updates, env_steps=runner.env_steps,
                      start_update=start_update, start_env_steps=start_env_steps,
                      total_s=total_s, training_s=training_s, prefill_s=prefill_s,
                      evaluation_s=evaluation_s, overhead_s=total_s-training_s-evaluation_s))
    finally:
        if runner is not None: runner.close()
    train.write_summary(output.name,"online",output)


if __name__ == "__main__":
    main()

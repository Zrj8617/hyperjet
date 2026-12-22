"""持久worker、全策略分支、回放GAE及短程吞吐验收。"""

import os
for _key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    """只在父进程载入学习模块，检查无torch子进程与全部分支。"""
    import signal
    def interrupted(signum,frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    import copy
    import importlib.util
    from unittest.mock import patch
    import resource
    import numpy as np
    import torch
    from environment_v2.settings import load_settings
    from experiments_v2.runs.online import OnlineRunner, build_args
    from methods_v2.mappo.policy import Policy
    from methods_v2.mappo.buffer import JointRolloutBuffer
    from methods_v2.learning.mappo import MAPPO
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--benchmark",choices=("NNM","HHM"))
    parser.add_argument("--cycles",type=int,default=5)
    parser.add_argument("--cases",nargs="+")
    parser.add_argument("--reward-mode",choices=("delay","energy"),default=None)
    parser.add_argument("--hold",type=Path)
    options = parser.parse_args()
    output = options.output
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    settings = load_settings(ROOT/"config")
    base = dict(flight="actor",placement="actor",train_seed=10)
    variants = dict(MMM={},NNM=dict(observation_mode="raw"),
                    HHM=dict(flight_encoder="hgnn",placement_actor="hgnn"),
                    HHH=dict(flight_encoder="hgnn",placement_actor="hgnn",critic="hgnn"),
                    heft=dict(placement="heft"),energy=dict(reward_mode="energy",ppo_epoch=2),
                    follow=dict(flight="follow",placement_actor="hgnn"),
                    mixed=dict(flight_encoder="hgnn",critic="hgnn",flight="actor",placement="heft_uav"))
    report = dict(checks={},device=options.device)
    if options.benchmark:
        selected = {options.benchmark:variants[options.benchmark]}
    else:
        selected = {k:v for k,v in variants.items() if not options.cases or k in options.cases}
    for label,overrides in selected.items():
        if options.reward_mode: overrides = overrides | dict(reward_mode=options.reward_mode)
        args = build_args(options.device,**(base|overrides))
        rows = []
        runner = OnlineRunner(settings,args,rows.append)
        pids = [p.pid for p in runner.processes]
        print("START",label,pids,flush=True)
        try:
            assert all(not i["torch_loaded"] for i in runner.worker_info)
            assert all(set(i["threads"].values()) == {"1"} for i in runner.worker_info)
            if not options.benchmark and label == "MMM":
                serial = OnlineRunner(settings,args,lambda x:None,parallel=False)
                error = 0.
                try:
                    for _ in range(3):
                        runner.step(False);serial.step(False)
                        for a,b in zip(runner.last_samples,serial.last_samples):
                            for key in ("state","observations","flight","placements","flight_log_probs","placement_log_probs"):
                                error = max(error,float(np.max(np.abs(a[key]-b[key]),initial=0)))
                        for a,b in zip(runner.last_results,serial.last_results):
                            assert a["reward"] == b["reward"]
                finally: serial.close()
                assert error == 0
                report["worker_equivalence"] = dict(max_error=error,torch_loaded=False)
            runner.prefill()
            batch,_,segments = runner.buffer.sample(args.batch_size,runner.rng,runner.round,runner.updates)
            assert len({episode for episode, _ in segments}) == args.batch_size
            for episode, start in segments:
                records = runner.buffer.episodes[episode]["records"][start:start + args.sequence_length]
                assert len({(r["env_id"],r["episode"]) for r in records}) == 1
                assert [r["slot"] for r in records] == list(range(records[0]["slot"],records[0]["slot"]+args.sequence_length))
                assert not any(r["done"] for r in records[:-1])
            assert len(batch["rewards"]) == args.batch_size*args.sequence_length
            expected = None
            if label == "HHH":
                torch.use_deterministic_algorithms(True)
                with torch.no_grad():
                    norm = runner.trainer.value_normalizer
                    mean,var = norm.running_mean_var()
                    following = runner.policy.critic(batch["next_global_graphs"],batch["next_global_stats"].to(options.device))
                    current = runner.policy.critic(batch["global_graphs"],batch["global_stats"].to(options.device))*var.sqrt()+mean
                    continuation = (1-batch["dones"].to(options.device)).reshape(-1,args.sequence_length,1)
                    deltas = (batch["rewards"].to(options.device)+args.gamma*(1-batch["dones"].to(options.device))*(following*var.sqrt()+mean)-current).reshape(-1,args.sequence_length,1)
                    advantages = torch.zeros_like(deltas)
                    gae = torch.zeros_like(deltas[:,0])
                    for slot in reversed(range(args.sequence_length)):
                        gae = deltas[:,slot]+args.gamma*args.gae_lambda*continuation[:,slot]*gae
                        advantages[:,slot] = gae
                    expected = advantages.reshape(-1,1)+current
            with patch.object(runner.trainer.value_normalizer,"update",wraps=runner.trainer.value_normalizer.update) as update:
                losses = runner.trainer.train_replay(batch)
                assert update.call_count == 1
            assert all(np.isfinite(list(losses.values())))
            gae_error = float((expected-runner.trainer.replay_targets).abs().max()) if expected is not None else 0.
            print("GAE_ERROR",label,gae_error,flush=True)
            if label == "HHH": torch.use_deterministic_algorithms(False)
            assert gae_error == 0
            assert torch.isfinite(runner.trainer.replay_targets).all()
            runner.sync_policy()
            runner.updates += 1
            if options.device.startswith("cuda"): torch.cuda.reset_peak_memory_stats()
            count = options.cycles*200 if options.benchmark else 5
            timed = [runner.step() for _ in range(count)]
            if options.hold:
                warm = timed[10:]
                ready = dict(arch=label,tau=sum(row["elapsed_s"] for row in warm)/len(warm),
                             samples=len(warm),gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                             rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                             cache_bytes=runner.buffer.memory_bytes())
                (output/"ready.json").write_text(json.dumps(ready,indent=2))
                while not options.hold.exists(): runner.step()
            path = output/label/"checkpoint.pt"
            runner.save_checkpoint(path)
            checkpoint = torch.load(path,map_location="cpu",weights_only=False)
            from methods_v2.mappo.policy import checkpoint_args
            # 既有评估/重放入口的模型恢复分支。
            from experiments_v2.checks.replay import load_policy
            from environment_v2.simulator import Simulator
            loaded,loaded_args = load_policy(path,settings,Simulator(settings).router)
            for name in runner.modules:
                assert all(torch.equal(a,b) for a,b in zip(getattr(loaded,name).parameters(),getattr(runner.sampler,name).parameters()))
            evaluation_start = perf_counter()
            evaluation = runner.evaluate(10)
            evaluation_seconds = perf_counter()-evaluation_start
            if label == "MMM" and not options.benchmark:
                from experiments_v2.runs import train
                train.initialize_worker(settings,args)
                actors = tuple(train.numpy_state(getattr(runner.sampler,n)) for n in runner.modules[:-1])
                result = train.collect_episode((1,0,actors,train.numpy_state(runner.sampler.critic),True))
                actual = next(row for row in rows if row["kind"] == "evaluation_episode" and row["episode"] == 0)
                evaluation_error = max(abs(actual[k]-v) for k,v in result["metrics"].report().items())
                assert evaluation_error == 0
                report["evaluation_equivalence"] = dict(max_error=evaluation_error)
            assert all(result["invalid"] == 0 for result in runner.last_results)
            step_rows = [r for r in rows if r["kind"] in ("train_step","evaluation_step")]
            assert all(abs(r["reward"]+r["delay_penalty"]+r["energy_penalty"]) < 1e-12 for r in step_rows)
            for episode_row in (r for r in rows if r["kind"] == "evaluation_episode"):
                episode_steps = [r for r in step_rows if r["kind"] == "evaluation_step" and r["episode"] == episode_row["episode"]]
                assert len(episode_steps) == settings.scheduling.arrival_slots
                assert abs(sum(r["reward"] for r in episode_steps)-episode_row["episode_return"]) < 1e-9
            if label == "MMM" and not options.benchmark:
                def reference(name,file):
                    spec = importlib.util.spec_from_file_location(name,ROOT/"reference"/file)
                    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
                rb = reference("methods_v2.mappo.reference_buffer","buffer.py")
                rl = reference("methods_v2.learning.reference_mappo","mappo.py")
                from methods_v2.mappo.features import FeatureBuilder
                from methods_v2.ers import ERS
                from environment_v2.simulator import Simulator
                env = Simulator(settings);builder=FeatureBuilder(settings,ERS(env.router,settings),"full")
                pa=Policy(builder,args);pb=copy.deepcopy(pa)
                ta,tb=MAPPO(pa,args),rl.MAPPO(pb,args)
                for trainer,cls in ((ta,JointRolloutBuffer),(tb,rb.JointRolloutBuffer)):
                    buf=cls(args);buf.add_episode(copy.deepcopy(runner.last_samples),[-.5]*5,[0.]*5)
                    trainer.train(buf,np.random.default_rng(22))
                err=max(float((a-b).abs().max()) for name in runner.modules
                        for a,b in zip(getattr(pa,name).parameters(),getattr(pb,name).parameters()))
                assert err < 1e-6
                report["default_regression"] = dict(parameter_max_error=err)
            keys=("environment_s","action_s","packing_s","learning_s","sync_s","elapsed_s")
            measured=timed[10:] if len(timed)>10 else timed
            means={k:float(np.mean([r[k] for r in measured])) for k in keys}
            report["checks"][label] = dict(pass_=True,gae_max_error=gae_error,evaluation=evaluation,
                worker_info=runner.worker_info,timing=means,evaluation_seconds=evaluation_seconds,
                fractions={k:means[k]/means["elapsed_s"] for k in keys[:-1]},
                cache_bytes=runner.buffer.memory_bytes(),rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                worker_rss_bytes={p: int(Path(f"/proc/{p}/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE") for p in pids},
                gpu_peak_bytes=torch.cuda.max_memory_allocated() if options.device.startswith("cuda") else None)
        finally:
            runner.close()
        assert not any(p.is_alive() for p in runner.processes)
        report["checks"][label]["workers_reaped"] = True
        (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        (output/f"{label}.jsonl").write_text("".join(json.dumps(row,allow_nan=False)+"\n" for row in rows))
        print("PASS",label,flush=True)
    print("ONLINE_PASS",flush=True)


if __name__ == "__main__": main()

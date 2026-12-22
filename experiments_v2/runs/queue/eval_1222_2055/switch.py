"""逐路在下一个完整断点切换评估间隔，接续原卡训练与绘图。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import signal
from schedule import evaluation_points
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "env"
sys.path.insert(0, str(SOURCE))
from experiments_v2.runs.dispatch import save, RUNS, PYTHON, GIB
from environment_v2.settings import load_settings

BASE = 64000
TARGET = 80000
OLD = HERE.parent / "state.json"
EXT = HERE.parent / "extend400_1222_1930"
STATE = EXT / "state.json"
VIEW = Path(os.environ.get("HYPERUAV_VIEW_PYTHON", sys.executable))


def log(*args):
    """在本批控制日志写时间和任务。"""
    print(datetime.now().isoformat(timespec="seconds"), *args, flush=True)


def seed(j):
    """返回本路独立数据目录。"""
    return Path(j["job"]) / f"seed{j['seed']}"


def arguments(j, job, checkpoint, remaining, extra=False):
    """继承原命令，仅替换续训点、增量批数和输出。"""
    args = j["command"].copy()
    args[args.index("--output")+1] = str(job)
    args[args.index("--resume")+1] = str(checkpoint)
    args[args.index("--total-cycles")+1] = str(remaining)
    args[args.index("--eval-every")+1] = "200"
    if extra:
        args[args.index(str(SOURCE/"experiments_v2/runs/online.py"))] = str(HERE/"online_gzip.py")
    return args


def read_batch(j):
    """读取当前最后一个完整训练批。"""
    with (seed(j)/"metrics.jsonl").open("rb") as stream:
        stream.seek(-180000,2)
        for line in reversed(stream.read().split(b"\n")[1:-1]):
            if line.startswith(b'{"kind": "update"'):
                return json.loads(line)



def command(pid):
    """读取进程实际参数，切换只针对本次启动的进程。"""
    return (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().strip("\0").split("\0")


def alive(pid):
    """检查原进程及其采样子进程是否已经退出。"""
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False


def check_job(j):
    """核对训练进程、物理卡号及本批工作目录。"""
    pid = j["pid"]
    assert command(pid) == j["command"][4:]
    env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    assert f"CUDA_VISIBLE_DEVICES={j['gpu']}".encode() in env
    assert Path(f"/proc/{pid}/cwd").resolve() == SOURCE
    return env



def inspect_checkpoint(j, n):
    """核对来源断点和轨迹索引，独立推算首次续训抽样。"""
    import torch
    import numpy as np
    src=seed(j)
    path=src/"checkpoints"/f"checkpoint_{n:06d}.pt"
    ck=torch.load(path,map_location="cpu",weights_only=False)
    assert ck["update"]==n and ck["env_steps"]==2000+5*n and ck["args"]["train_seed"]==j["seed"]
    assert ck["checkpoint_scope"]=="replay" and len(ck["rollouts"])==len(ck["env_seeds"])==5
    assert all(ck[k] is not None for k in ("actor","critic","actor_optimizer","critic_optimizer",
               "value_normalizer","torch_rng","cuda_rng","numpy_rng"))
    pool=Path(ck["pool"]["directory"])
    index=ck["pool"]["offsets"]
    assert all(not r["actions"] and r["action_rng"] is not None for r in ck["rollouts"])
    assert all(ck[k]["state"] for k in ("actor_optimizer","critic_optimizer"))
    assert pool==(src/"checkpoints"/f"pool_{n:06d}").resolve()
    assert len(index)==ck["env_steps"]//200 and all(len(v)==201 for v in index.values())
    assert all((pool/f"{k}.bin").stat().st_size==v[-1] for k,v in index.items())
    assert all((src/f"{f}.jsonl").stat().st_size>=ck[f+"_bytes"] for f in ("metrics","steps"))
    rng=np.random.default_rng()
    rng.bit_generator.state=ck["numpy_rng"]
    selected=rng.choice(list(index),5,replace=False).tolist()
    return dict(update=n,path=str(path),metrics=ck["metrics_bytes"],steps=ck["steps_bytes"],
                segments=[[k,int(rng.integers(73))] for k in selected])


def launch(info):
    """原进程正常退出才接续，每路仍绑定原物理卡。"""
    job=Path(info["job"])
    job.mkdir()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(info["gpu"]),CUDA_DEVICE_ORDER="PCI_BUS_ID",
             NUMPY_MADVISE_HUGEPAGE="0")
    with (job/"run.log").open("x") as out:
        proc=subprocess.Popen(info["command"],cwd=SOURCE,env=env,stdout=out,stderr=subprocess.STDOUT)
    info.update(pid=proc.pid,started=datetime.now().isoformat(),status="resuming")
    save(job/"launch.json",info)
    log("START",info["key"],proc.pid,info["gpu"],job)
    return proc


def check_first(info, final):
    """检查断点后首批的样本和计数，链接完整的历史编号断点及池。"""
    base=info["checkpoint"]["update"]
    dest=seed(info)
    prev=Path(info["checkpoint"]["path"]).parent
    metrics=dest/"metrics.jsonl"
    if not metrics.exists() or metrics.stat().st_size<=info["checkpoint"]["metrics"]:
        return
    with metrics.open("rb") as stream:
        stream.seek(info["checkpoint"]["metrics"])
        row=next((json.loads(l) for l in stream if l.endswith(b"\n") and l.startswith(b'{"kind": "update"')),None)
    if row is None:
        return
    assert (row["update"],row["env_steps"],row["buffer_slots"],row["actor_steps"],row["critic_steps"])==(base+1,2005+5*base,2005+5*base,5*(base+1),5*(base+1))
    assert row["segments"]==info["checkpoint"]["segments"]
    if final == BASE:
        assert (dest/"steps.jsonl").stat().st_size>=info["checkpoint"]["steps"]
    else:
        assert (dest/"steps.jsonl.gz").stat().st_size>0
    cfg=json.loads((dest/"config/online.json").read_text())
    assert (cfg["start_update"],cfg["total_cycles"],cfg["start_env_steps"])==(base,final-base,2000+base*5)
    old=json.loads((prev.parent/"config/online.json").read_text())
    changed={"method_config_path","total_cycles","start_update","start_env_steps","resume_checkpoint","eval_every"}
    assert all(cfg[k]==v for k,v in old.items() if k not in changed)
    assert cfg["eval_every"]==200 and cfg["checkpoint_every"]==4000
    assert cfg["resume_checkpoint"]==info["checkpoint"]["path"]
    check_job(info)
    assert len(json.loads((dest.parent/"workers.json").read_text()))==5
    assert b"NUMPY_MADVISE_HUGEPAGE=0" in Path(f"/proc/{info['pid']}/environ").read_bytes().split(b"\0")
    ck=dest/"checkpoints"
    assert (ck/f"checkpoint_{base:06d}.pt").stat().st_size and (ck/"best.pt").stat().st_size
    for n in range(4000,base+1,4000):
        name=f"checkpoint_{n:06d}.pt"
        if n<base:
            (ck/name).hardlink_to(prev/name)
        pool=f"pool_{n:06d}"
        (ck/pool).symlink_to(os.path.relpath(prev/pool,ck),target_is_directory=True)
        assert (ck/pool/"0.bin").samefile(dest/"replay/0.bin")
    if final==BASE:
        group=dest.parents[2]
        for link,target in [(group/dest.name,dest)]+([(group/"config",dest.parent/"config")] if info["seed"]==10 else []):
            assert link.is_symlink()
            temp=link.with_suffix(".eval")
            temp.symlink_to(os.path.relpath(target,group),target_is_directory=True)
            temp.replace(link)
    info.update(buffer_slots=row["buffer_slots"],status="running",first_update=datetime.now().isoformat())
    log("HEALTHY",info["key"],info["pid"],row["update"],row["env_steps"],row["segments"])


def verify_seed(path, final):
    """从真实日志逐行核对预算、合法性、评估点和断点。"""
    updates = 0
    evaluations = []
    episodes = []
    last = {}
    with (path / "metrics.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            kind = row["kind"]
            if row.get("invalid_placements", 0):
                raise ValueError((path, kind, "invalid_placements"))
            if kind == "update":
                updates += 1
                assert row["update"] == updates and row["env_steps"] == 2000 + 5*updates
                assert row["sampled_slots"] == 640 and len(row["epochs"]) == 5
                assert row["actor_steps"] == row["critic_steps"] == 5*updates
                assert all(math.isfinite(v) for e in row["epochs"] for v in e.values())
                last[kind] = row
            elif kind == "evaluation_episode":
                episodes.append((row["update"], row["seed"], row["episode"]))
            elif kind == "evaluation":
                assert row["env_steps"] == 2000+5*row["update"]
                evaluations.append(row["update"])
                last[kind] = row
    end=2000+5*final
    assert updates == final and row["kind"] == "run_timing" and row["env_steps"] == end
    assert evaluations == evaluation_points(path, final)
    assert episodes == [(n, 1, i) for n in evaluations for i in range(10)]
    assert last["evaluation"]["env_steps"] == end
    assert last["update"]["completed_episodes"] == end//200
    ck = path / "checkpoints"
    assert len(list(ck.glob("checkpoint_*.pt"))) == final//4000
    for name in ("best.pt", "latest.pt"):
        assert (ck / name).stat().st_size
    for n in range(4000, final+1, 4000):
        assert (ck / f"checkpoint_{n:06d}.pt").stat().st_size
        pool = ck / f"pool_{n:06d}"
        assert len(list(pool.glob("*.bin"))) == (2000 + n*5)//200
        assert (pool / "0.bin").samefile(path / "replay/0.bin")
    return last


def finish_group(run, final):
    """核对成功后归并，绘图失败单独留存，不重训。"""
    status = dict(summary="pending", plots={})
    target = run / "finish.json"
    try:
        seeds = {f"seed{k}": verify_seed(run / f"seed{k}",final) for k in (10, 11, 12)}
        save(run / "summary.json", dict(name=run.name, command="online", seeds=seeds))
        status["summary"] = "done"
    except Exception:
        status["summary"] = traceback.format_exc()
        save(target, status)
        return
    save(target, status)
    for label in [*seeds, "summary"]:
        out = run / "figures" / label
        out.mkdir(parents=True)
        cmd = [PYTHON, "-B", str(SOURCE / "experiments_v2/runs/plot.py"),
               "--run", str(run), "--output", str(out), "--health", "tasks"]
        if label != "summary":
            cmd.extend(["--training", "--seed", label[4:]])
        with (out / "plot.log").open("w") as log:
            code = subprocess.call(cmd, cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT)
        status["plots"][label] = dict(command=cmd, exit=code)
        try:
            data = json.loads((out / "plot_summary.json").read_text())
            assert set(data["sources"][run.name]) == (set(seeds) if label == "summary" else {label})
            assert data["figures"] and all(Path(p).stat().st_size for p in data["figures"])
        except Exception:
            status["plots"][label]["error"] = traceback.format_exc()
        save(target, status)



def prepare(b,c):
    """只读确认本批正在执行的命令、卡位和原续训目录。"""
    assert b["controller"]==739621 and c["controller"]==957699
    assert command(739621)[-2:]==["handoff.py","--run"] and command(957699)[-2:]==["extend.py","--run"]
    assert not b["pending"] and not b["paused"] and len(c["pending"])==len(b["jobs"])==12
    assert not (HERE/"before_b.json").exists()
    from experiments_v2.runs import online
    settings=load_settings(SOURCE/"config")
    for key,j in b["jobs"].items():
        assert j["status"]=="running" and b"NUMPY_MADVISE_HUGEPAGE=0" in check_job(j)
        src=seed(j)
        assert src==(Path(b["groups"][key[0]])/src.name).resolve()
        assert load_settings(src/"config")==settings
        row=read_batch(j)
        n=max(int(p.stem.split("_")[-1]) for p in (src/"checkpoints").glob("checkpoint_*.pt"))
        ck=inspect_checkpoint(j,n)
        cfg=json.loads((src/"config/online.json").read_text())
        assert cfg["start_update"]+cfg["total_cycles"]==BASE
        assert (cfg["eval_every"],cfg["checkpoint_every"],cfg["num_envs"],cfg["ppo_epoch"])==(2000,4000,5,5)
        target=n+4000
        if row["update"]>target:
            raise RuntimeError(key)
        job=Path(j["job"]+"-eval200")
        assert not job.exists()
        j["switch_update"]=target
        j["next_job"]=str(job)
        j["next_command"]=arguments(j,job,src/"checkpoints"/f"checkpoint_{target:06d}.pt",BASE-target)
        other=c["jobs"][key]
        assert other["status"]=="waiting" and not Path(other["job"]).exists()
        assert other["gpu"]==j["gpu"] and other["source"]==j["job"]
        other.update(source=str(job),source_pid=None,command=arguments(j,other["job"],
                     job/src.name/"checkpoints/checkpoint_064000.pt",TARGET-BASE,True))
        argv=sys.argv
        try:
            sys.argv=arguments(j,job,ck["path"],BASE-n)[7:]
            conf,_,args,path,state=online.parse_options()
            assert str(path)==ck["path"] and args.eval_every==200 and args.total_cycles==BASE-n
            assert all(vars(args)[k]==v for k,v in state["args"].items()
                       if k not in ("method_config_path","total_cycles","eval_every"))
            assert load_settings(conf)==settings
        finally:
            sys.argv=argv
        log("PLAN",key,j["pid"],j["gpu"],row["update"],row["env_steps"],target,BASE-target,ck["path"])
    log("READY",settings.uav.transmit_power_w,settings.channel.min_received_power_dbm,
        round(shutil.disk_usage(RUNS).free/GIB,2))


def stop_saved(j):
    """只在原子保存完编号断点、最新权重和最佳权重后交接。"""
    n=j["switch_update"]
    ck=seed(j)/"checkpoints"
    path=ck/f"checkpoint_{n:06d}.pt"
    if not path.exists() or (ck/"latest.pt").stat().st_mtime_ns<path.stat().st_mtime_ns:
        if not alive(j["pid"]):
            raise RuntimeError("原进程意外退出")
        return
    if (ck/"best.tmp").exists():
        return
    check_job(j)
    info=inspect_checkpoint(j,n)
    if (ck/"best.tmp").exists():
        return
    if (seed(j)/"metrics.jsonl").stat().st_size!=info["metrics"]:
        # 极端磁盘拥塞若错过边界，不能让看板偏移倒退。
        n+=4000
        j["switch_update"]=n
        j["next_command"]=arguments(j,j["next_job"],ck/f"checkpoint_{n:06d}.pt",BASE-n)
        log("NEXT_BOUNDARY",j["key"],n)
        return
    workers=json.loads((Path(j["job"])/"workers.json").read_text())
    j.update(checkpoint=info,workers=[w["pid"] for w in workers],status="switching")
    os.kill(j["pid"],signal.SIGTERM)
    log("SAVED",j["key"],j["pid"],n,info)


def restart(j):
    """等待旧采样进程全部退出后在原卡使用同一入口。"""
    if any(alive(p) for p in [j["pid"],*j["workers"]]):
        return
    j.update(original_pid=j["pid"],original_job=j["job"],job=j.pop("next_job"),
             command=j.pop("next_command"),resume=j["checkpoint"])
    return launch(j)


def run():
    """沿用两个正式目录，一次接管两段及串行绘图。"""
    b=json.loads(OLD.read_text())
    c=json.loads(STATE.read_text())
    prepare(b,c)
    if sys.argv[1:]==["--check"]:
        return
    assert sys.argv[1:]==["--run"]
    for label,path in [("b",OLD),("c",STATE)]:
        shutil.copyfile(path,HERE/f"before_{label}.json")
    for state,path in [(c,STATE),(b,OLD)]:
        os.kill(state["controller"],signal.SIGTERM)
        state.update(controller=os.getpid(),control_dir=str(HERE),eval_every=200)
        (path.parent/"controller.pid").write_text(str(os.getpid())+"\n")
        save(path,state)
    c["source_controller"]=os.getpid()
    save(STATE,c)
    log("TAKEOVER",os.getpid())
    jobs=b["jobs"]
    waiting=set(jobs)
    processes={}
    finishes={}
    reader=None
    with ThreadPoolExecutor(max_workers=1) as pool:
        while waiting or processes or c["pending"]:
            for k in list(waiting):
                j=jobs[k]
                try:
                    if j["status"]=="running":
                        n=j["switch_update"]
                        stop_saved(j)
                        if j["status"]!="running" or n!=j["switch_update"]:
                            save(OLD,b)
                    else:
                        proc=restart(j)
                        if proc is not None:
                            processes[BASE,k]=proc
                            waiting.remove(k)
                            c["jobs"][k]["source_pid"]=proc.pid
                            save(OLD,b)
                            save(STATE,c)
                except Exception:
                    j.update(status="handoff_error",error=traceback.format_exc())
                    log("HANDOFF_ERROR",k,j["error"])
                    save(OLD,b)
                    waiting.discard(k)
            for (final,k),proc in list(processes.items()):
                state,path=(b,OLD) if final==BASE else (c,STATE)
                j=state["jobs"][k]
                code=proc.poll()
                if code is None:
                    if j["status"]=="resuming":
                        try:
                            check_first(j,final)
                        except Exception:
                            j.update(status="verify_error",error=traceback.format_exc())
                            log("VERIFY_ERROR",k,j["error"])
                        if j["status"]!="resuming":
                            save(path,state)
                    continue
                del processes[final,k]
                ok=code==0 and j["status"]=="running"
                j.update(status="done" if ok else "failed",exit=code,ended=datetime.now().isoformat())
                (Path(j["job"])/"exit").write_text(str(code))
                log("EXIT",final,k,code)
                save(path,state)
                g=k[0]
                if all(state["jobs"][g+str(i)]["status"]=="done" for i in (10,11,12)):
                    finishes[final,g]=pool.submit(finish_group,Path(state["groups"][g]),final)
            for k in c["pending"].copy():
                src=jobs[k]
                if src["status"] in ("running","switching","resuming"):
                    continue
                j=c["jobs"][k]
                try:
                    assert src["status"]=="done" and src["exit"]==0 and src["job"]==j["source"]
                    assert read_batch(src)["update"]==BASE
                    free=subprocess.check_output(["nvidia-smi","-i",str(j["gpu"]),
                          "--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
                    if int(free.strip())<2048 or shutil.disk_usage(RUNS).free/GIB < 4*len(c["pending"]):
                        time.sleep(2)
                        continue
                    j["checkpoint"]=inspect_checkpoint(src,BASE)
                    processes[TARGET,k]=launch(j)
                except Exception:
                    j.update(status="blocked",error=traceback.format_exc())
                    log("BLOCKED",k,j["error"])
                c["pending"].remove(k)
                save(STATE,c)
            if reader is None and any(j["status"]=="running" for j in c["jobs"].values()):
                with (EXT/"reader.log").open("x") as out:
                    reader=subprocess.Popen(["nice","-n","10",str(VIEW),"-B","-u",str(EXT/"curves.py")],
                                            cwd=SOURCE,stdout=out,stderr=subprocess.STDOUT)
                c["reader"]=reader.pid
                save(STATE,c)
                log("TRACKING",reader.pid)
            time.sleep(.05 if waiting else 2)
        for (final,g),future in finishes.items():
            future.result()
            state,path=(b,OLD) if final==BASE else (c,STATE)
            status=json.loads((Path(state["groups"][g])/"finish.json").read_text())
            state.setdefault("finished",{})[g]=status["summary"]=="done" and all(
                p["exit"]==0 and "error" not in p for p in status["plots"].values())
            save(path,state)
            log("FINISH",final,g,state["finished"][g])
    if reader is not None:
        log("TRACKING_EXIT",reader.wait())
    if len(finishes)!=8 or not all(all(state["finished"].values()) for state in (b,c)):
        sys.exit(1)


if __name__=="__main__":
    run()

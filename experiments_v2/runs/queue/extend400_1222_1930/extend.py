"""在原卡等各路正常完成 320 回合，再续 80 回合并按 400 回合预算核对和绘图。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "env"
sys.path.insert(0, str(SOURCE))
from experiments_v2.runs.dispatch import create_runs, save, RUNS, PYTHON, GIB
from environment_v2.settings import load_settings

BASE = 64000
TARGET = 80000
OLD = HERE.parent / "state.json"
STATE = HERE / "state.json"
TRACK = RUNS.parent / "tracking_envsteps" / HERE.name
VIEW = Path(os.environ.get("HYPERUAV_VIEW_PYTHON", sys.executable))


def log(*args):
    """在本批控制日志写时间和任务。"""
    print(datetime.now().isoformat(timespec="seconds"), *args, flush=True)


def seed(j):
    """返回本路独立数据目录。"""
    return Path(j["job"]) / f"seed{j['seed']}"


def arguments(j, job, checkpoint):
    """继承原命令，仅替换续训点、增量批数和输出。"""
    args = j["command"].copy()
    args[args.index("--output")+1] = str(job)
    args[args.index("--resume")+1] = str(checkpoint)
    args[args.index("--total-cycles")+1] = str(TARGET-BASE)
    return args


def read_batch(j):
    """读取当前最后一个完整训练批。"""
    with (seed(j)/"metrics.jsonl").open("rb") as stream:
        stream.seek(-180000,2)
        for line in reversed(stream.read().split(b"\n")[1:-1]):
            if line.startswith(b'{"kind": "update"'):
                return json.loads(line)


def preflight(old):
    """核对 12 路的预算、已切换的大页设置、设备和可复用配置。"""
    assert old["controller"]==739621 and not old["pending"] and len(old["jobs"])==12
    assert VIEW.exists() and not STATE.exists()
    settings = load_settings(SOURCE/"config")
    assert settings.uav.transmit_power_w==.1 and settings.channel.min_received_power_dbm==-80
    cards = []
    for key,j in sorted(old["jobs"].items()):
        assert j["status"]=="running" and Path(f"/proc/{j['pid']}/cwd").resolve()==SOURCE
        assert Path(f"/proc/{j['pid']}/cmdline").read_bytes().decode().strip("\0").split("\0")==j["command"][4:]
        assert b"NUMPY_MADVISE_HUGEPAGE=0" in Path(f"/proc/{j['pid']}/environ").read_bytes().split(b"\0")
        assert Path(j["job"]).parent.parent==Path(old["groups"][key[0]])
        assert load_settings(seed(j)/"config")==settings
        args=json.loads((seed(j)/"config/online.json").read_text())
        assert args["start_update"]+args["total_cycles"]==BASE
        assert (args["num_envs"],args["initial_episodes"],args["eval_every"],args["checkpoint_every"])==(5,2,2000,4000)
        row=read_batch(j)
        assert row["env_steps"]==2000+row["update"]*5
        cards.append(j["gpu"])
        log("SOURCE",key,j["pid"],j["gpu"],row["update"],row["env_steps"])
    assert sorted(cards)==[0,0,1,1,2,2,3,3,4,4,6,6]
    log("PREFLIGHT_OK",settings.uav.transmit_power_w,settings.channel.min_received_power_dbm,BASE,TARGET)


def space(sources, pending):
    """预留原段尚未写入的数据、续段日志和新增轨迹，已封口池按硬链接计。"""
    remaining=0
    for j in sources.values():
        if j["status"]=="running":
            remaining+=7.5*(322000-read_batch(j)["env_steps"])/322000
    # 每路续段需一份完整日志、新增 8 万步经验及看板记录。
    needed=remaining+5.6*len(pending)
    free=shutil.disk_usage(RUNS).free/GIB
    log("DISK_GiB",round(free,2),"remaining",round(needed,2))
    return free>=needed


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
    assert pool==(src/"checkpoints"/f"pool_{n:06d}").resolve()
    assert len(index)==ck["env_steps"]//200 and all(len(v)==201 for v in index.values())
    assert all((pool/f"{k}.bin").stat().st_size==v[-1] for k,v in index.items())
    assert all((src/f"{f}.jsonl").stat().st_size>=ck[f+"_bytes"] for f in ("metrics","steps"))
    rng=np.random.default_rng()
    rng.bit_generator.state=ck["numpy_rng"]
    selected=rng.choice(list(index),5,replace=False).tolist()
    return dict(path=str(path),metrics=ck["metrics_bytes"],steps=ck["steps_bytes"],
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


def check_first(info):
    """检查 64001 批的样本和计数，链接完整的历史编号断点及池。"""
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
    assert (row["update"],row["env_steps"],row["buffer_slots"],row["actor_steps"],row["critic_steps"])==(64001,322005,322005,320005,320005)
    assert row["segments"]==info["checkpoint"]["segments"]
    assert (dest/"steps.jsonl").stat().st_size>=info["checkpoint"]["steps"]
    cfg=json.loads((dest/"config/online.json").read_text())
    assert (cfg["start_update"],cfg["total_cycles"],cfg["start_env_steps"])==(BASE,TARGET-BASE,322000)
    assert len(json.loads((dest.parent/"workers.json").read_text()))==5
    assert b"NUMPY_MADVISE_HUGEPAGE=0" in Path(f"/proc/{info['pid']}/environ").read_bytes().split(b"\0")
    ck=dest/"checkpoints"
    assert (ck/"checkpoint_064000.pt").stat().st_size and (ck/"best.pt").stat().st_size
    for n in range(4000,BASE+1,4000):
        name=f"checkpoint_{n:06d}.pt"
        if n<BASE:
            (ck/name).hardlink_to(prev/name)
        pool=f"pool_{n:06d}"
        (ck/pool).symlink_to(os.path.relpath(prev/pool,ck),target_is_directory=True)
        assert (ck/pool/"0.bin").samefile(dest/"replay/0.bin")
    info.update(status="running",first_update=datetime.now().isoformat())
    log("HEALTHY",info["key"],info["pid"],row["update"],row["env_steps"],row["segments"])


def verify_seed(path):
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
                evaluations.append(row["update"])
                last[kind] = row
    assert updates == TARGET and row["kind"] == "run_timing" and row["env_steps"] == 402000
    assert evaluations == list(range(2000, TARGET+1, 2000))
    assert episodes == [(n, 1, i) for n in evaluations for i in range(10)]
    assert last["evaluation"]["env_steps"] == 402000
    assert last["update"]["completed_episodes"] == 2010
    ck = path / "checkpoints"
    assert len(list(ck.glob("checkpoint_*.pt"))) == 20
    for name in ("best.pt", "latest.pt"):
        assert (ck / name).stat().st_size
    for n in range(4000, TARGET+1, 4000):
        assert (ck / f"checkpoint_{n:06d}.pt").stat().st_size
        pool = ck / f"pool_{n:06d}"
        assert len(list(pool.glob("*.bin"))) == (2000 + n*5)//200
        assert (pool / "0.bin").samefile(path / "replay/0.bin")
    return last


def finish_group(run):
    """核对成功后归并，绘图失败单独留存，不重训。"""
    status = dict(summary="pending", plots={})
    target = run / "finish.json"
    try:
        seeds = {f"seed{k}": verify_seed(run / f"seed{k}") for k in (10, 11, 12)}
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


def plan(old,groups):
    """为每路固定来源、续训增量和设备。"""
    jobs={}
    for key,j in old["jobs"].items():
        job=groups[key[0]]/".jobs"/str(j["seed"])
        ck=seed(j)/"checkpoints/checkpoint_064000.pt"
        jobs[key]=dict(key=key,seed=j["seed"],gpu=j["gpu"],job=str(job),source=j["job"],
                       source_pid=j["pid"],command=arguments(j,job,ck),status="waiting",
                       NUMPY_MADVISE_HUGEPAGE=0)
    return jobs


def check_parse(old):
    """仅用已经完成的第二个断点检查再次续训的参数解析，不采样、不更新。"""
    from experiments_v2.runs import online
    j=old["jobs"]["B11"]
    ck=inspect_checkpoint(j,8000)
    args=arguments(j,HERE/"unused",ck["path"])
    sys.argv=args[7:]
    config,_,opts,resume,state=online.parse_options()
    assert str(resume)==ck["path"] and state["update"]==8000
    assert opts.total_cycles==16000 and opts.train_seed==11
    assert load_settings(config)==load_settings(SOURCE/"config")
    assert all(vars(opts)[k]==v for k,v in state["args"].items() if k not in ("total_cycles","method_config_path"))
    log("SECOND_RESUME_PARSE_OK",state["update"],opts.total_cycles,opts.device,opts.reward_mode,ck["segments"])


def run():
    """按原队列正常退出码逐路接续，四组串行绘图。"""
    old=json.loads(OLD.read_text())
    preflight(old)
    assert space(old["jobs"],old["jobs"])
    if sys.argv[1:]==["--check"]:
        check_parse(old)
        return
    assert sys.argv[1:]==["--run"]
    groups=create_runs()
    jobs=plan(old,groups)
    pending=list(jobs)
    state=dict(controller=os.getpid(),source=str(OLD),source_controller=old["controller"],
               groups={k:str(g) for k,g in groups.items()},jobs=jobs,pending=pending,
               start_update=BASE,total_cycles=TARGET-BASE,target_update=TARGET,
               target_env_steps=402000,episodes_per_env=400,initial_episodes=2)
    save(STATE,state)
    log("QUEUED",os.getpid(),state["groups"],pending)
    running,finishes={},{}
    reader=None
    with ThreadPoolExecutor(max_workers=1) as pool:
        while pending or running:
            source=json.loads(OLD.read_text())["jobs"]
            for key in pending.copy():
                src=source[key]
                if src["status"]=="running":
                    continue
                info=jobs[key]
                try:
                    assert src["status"]=="done" and src["exit"]==0 and src["job"]==info["source"]
                    assert (Path(src["job"])/"exit").read_text().strip()=="0"
                    assert read_batch(src)["update"]==BASE
                    gpu=subprocess.check_output(["nvidia-smi","-i",str(info["gpu"]),
                          "--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
                    if int(gpu.strip())<2048 or not space(source,pending):
                        log("WAIT_RESOURCE",key,gpu.strip())
                        continue
                    info["checkpoint"]=inspect_checkpoint(src,BASE)
                    running[key]=launch(info)
                except Exception:
                    info.update(status="blocked",error=traceback.format_exc())
                    log("BLOCKED",key,info["error"])
                pending.remove(key)
                save(STATE,state)
            for key,proc in list(running.items()):
                info=jobs[key]
                code=proc.poll()
                if code is None:
                    if info["status"]=="resuming":
                        try:
                            check_first(info)
                        except Exception:
                            info.update(status="verify_error",error=traceback.format_exc())
                            log("VERIFY_ERROR",key,info["error"])
                        save(STATE,state)
                    continue
                del running[key]
                ok=code==0 and info["status"]=="running"
                info.update(status="done" if ok else "failed",exit=code,ended=datetime.now().isoformat())
                (Path(info["job"])/"exit").write_text(str(code))
                log("EXIT",key,code)
                save(STATE,state)
                g=key[0]
                if all(jobs[g+str(n)]["status"]=="done" for n in (10,11,12)):
                    finishes[g]=pool.submit(finish_group,groups[g])
            if reader is None and any(j["status"]=="running" for j in jobs.values()):
                with (HERE/"reader.log").open("x") as out:
                    reader=subprocess.Popen(["nice","-n","10",str(VIEW),"-B","-u",str(HERE/"curves.py")],
                                            cwd=SOURCE,stdout=out,stderr=subprocess.STDOUT)
                state["reader"]=reader.pid
                save(STATE,state)
                log("TRACKING",reader.pid)
            if pending or running:
                time.sleep(3 if running else 20)
        for group,future in finishes.items():
            future.result()
            status=json.loads((groups[group]/"finish.json").read_text())
            log("FINISH",group,status["summary"],status["plots"].keys())
            state.setdefault("finished",{})[group]=status["summary"]=="done" and all(
                p["exit"]==0 and "error" not in p for p in status["plots"].values())
            save(STATE,state)
    if reader is not None:
        log("TRACKING_EXIT",reader.wait())
    if len(finishes)!=4 or not all(state["finished"].values()):
        sys.exit(1)


if __name__=="__main__":
    run()


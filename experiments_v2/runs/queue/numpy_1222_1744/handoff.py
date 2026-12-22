"""只在本批首个完整断点切换 NumPy 大页设置，复用原训练入口和归并绘图。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent
SOURCE = CONTROL / "env"
sys.path.insert(0, str(SOURCE))
from environment_v2.settings import load_settings
from experiments_v2.runs import dispatch

STATE = CONTROL / "state.json"
data = json.loads(STATE.read_text())
jobs = data["jobs"]
groups = {g: Path(v) for g,v in data["groups"].items()}
origin = {k: dict(v) for k,v in jobs.items()}


def log(*items):
    """记录本次切换和训练退出时间。"""
    print(datetime.now().isoformat(timespec="milliseconds"), *items, flush=True)


def seed_path(j):
    """返回进程实际写入的种子目录。"""
    return Path(j["job"]) / f"seed{j['seed']}"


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


def preflight():
    """检查提交给训练入口的配置、启动身份和目录。"""
    assert np.core.multiarray._get_madvise_hugepage() == 0
    assert not data["pending"] and not data["paused"] and set(jobs) == set(dispatch.ORDER)
    assert data["controller"] == 605599 and command(605599)[-1] == str(SOURCE/"experiments_v2/runs/dispatch.py")
    assert dispatch.CONTROL == CONTROL and all(p.name.endswith("_1222b") for p in groups.values())
    assert not (HERE / "original.json").exists()
    settings = load_settings(SOURCE / "config")
    for key,j in jobs.items():
        seed = seed_path(j)
        check_job(j)
        assert j["status"] == "running" and (groups[key[0]] / seed.name).resolve() == seed
        assert not Path(j["job"]+"-numpy0").exists()
        assert load_settings(seed/"config") == settings
        cfg = json.loads((seed/"config/online.json").read_text())
        assert cfg["total_cycles"] == 64000 and cfg["checkpoint_every"] == 4000
        assert cfg["reward_mode"] == "v1" and cfg["train_seed"] == j["seed"]
        assert not (seed/"checkpoints/latest.pt").exists()
        log("WAIT",key,j["gpu"],j["pid"],seed)
    assert dispatch.check_space(jobs, [], jobs)
    log("CHECK_OK",np.__version__,settings.uav.transmit_power_w,settings.channel.min_received_power_dbm)


def read_checkpoint(j):
    """校验原子落盘的模型、优化器、随机流、经验池和日志边界。"""
    seed = seed_path(j)
    path = seed / "checkpoints/checkpoint_004000.pt"
    state = torch.load(path,map_location="cpu",weights_only=False)
    assert state["checkpoint_scope"] == "replay" and state["args"]["train_seed"] == j["seed"]
    assert state["update"] == 4000 and state["env_steps"] == 22000
    assert all(state[name] is not None for name in ("actor","critic","actor_optimizer","critic_optimizer",
               "value_normalizer","torch_rng","cuda_rng","numpy_rng"))
    assert len(state["rollouts"]) == len(state["env_seeds"]) == 5
    assert all(not r["actions"] and r["action_rng"] is not None for r in state["rollouts"])
    pool = Path(state["pool"]["directory"])
    offsets = state["pool"]["offsets"]
    assert pool == path.parent/"pool_004000" and len(offsets) == 110
    assert all(len(index)==201 and (pool/f"{k}.bin").stat().st_size==index[-1] for k,index in offsets.items())
    for name in ("metrics","steps"):
        assert (seed/(name+".jsonl")).stat().st_size >= state[name+"_bytes"]
    rng = np.random.default_rng()
    rng.bit_generator.state = state["numpy_rng"]
    selected = rng.choice(list(offsets), 5, replace=False).tolist()
    return dict(checkpoint=str(path),metrics_bytes=state["metrics_bytes"],steps_bytes=state["steps_bytes"],
                segments=[[k,int(rng.integers(len(offsets[k])-128))] for k in selected])


def stop_at_checkpoint(key):
    """断点验证成功才请求原入口正常回收自己的五个 worker。"""
    j = jobs[key]
    resume = read_checkpoint(j)
    check_job(j)
    workers = json.loads((Path(j["job"])/"workers.json").read_text())
    resume["old_workers"] = [w["pid"] for w in workers]
    assert (seed_path(j)/"metrics.jsonl").stat().st_size == resume["metrics_bytes"]
    dispatch.save(HERE/f"{key}.json",resume)
    os.kill(j["pid"], signal.SIGTERM)
    j.update(status="switching",resume=resume,stopped=datetime.now().isoformat())
    log("SAVED",key,j["pid"],resume)
    dispatch.save(STATE,data)


def restart(key):
    """原进程退出后，原卡原种子再跑剩余 60000 批。"""
    old = jobs[key]
    resume = old["resume"]
    job = Path(old["job"]+"-numpy0")
    args = old["command"].copy()
    args[args.index("--output")+1] = str(job)
    args[args.index("--total-cycles")+1] = "60000"
    args.extend(["--resume",resume["checkpoint"]])
    job.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(old["gpu"]),CUDA_DEVICE_ORDER="PCI_BUS_ID",
               NUMPY_MADVISE_HUGEPAGE="0")
    with (job/"run.log").open("x") as out:
        proc = subprocess.Popen(args,cwd=SOURCE,env=env,stdout=out,stderr=subprocess.STDOUT)
    j = dict(key=key,gpu=old["gpu"],seed=old["seed"],pid=proc.pid,job=str(job),command=args,
             started=datetime.now().isoformat(),original_pid=old["pid"],original_job=old["job"],
             resume=resume,status="resuming",NUMPY_MADVISE_HUGEPAGE=0)
    jobs[key] = j
    dispatch.save(job/"launch.json",j)
    dispatch.save(STATE,data)
    log("RESUME",key,j["gpu"],proc.pid,job)
    return proc


def publish(key):
    """核对首批随机抽样和累计步数，再原子切换种子浏览链接。"""
    j = jobs[key]
    seed = seed_path(j)
    resume = j["resume"]
    metrics = seed/"metrics.jsonl"
    if not metrics.exists() or metrics.stat().st_size <= resume["metrics_bytes"]:
        return
    with metrics.open("rb") as f:
        f.seek(resume["metrics_bytes"])
        row = next((json.loads(l) for l in f if l.endswith(b"\n") and b'"kind": "update"' in l),None)
    if row is None:
        return
    assert (row["update"],row["env_steps"],row["actor_steps"],row["critic_steps"]) == (4001,22005,20005,20005)
    assert row["segments"] == resume["segments"] and row["buffer_slots"] == 22005
    assert b"NUMPY_MADVISE_HUGEPAGE=0" in check_job(j)
    workers = json.loads((Path(j["job"])/"workers.json").read_text())
    assert len(workers)==5 and all(alive(w["pid"]) for w in workers)
    cfg = json.loads((seed/"config/online.json").read_text())
    original = seed_path(origin[key])
    previous = json.loads((original/"config/online.json").read_text())
    assert cfg["start_update"] == 4000 and cfg["total_cycles"] == 60000
    assert all(cfg[k]==v for k,v in previous.items() if k not in ("method_config_path","total_cycles"))
    assert (seed/"steps.jsonl").stat().st_size >= resume["steps_bytes"]
    ck = seed/"checkpoints"
    assert (ck/"checkpoint_004000.pt").stat().st_size and (ck/"best.pt").stat().st_size
    pool = original/"checkpoints/pool_004000"
    assert (pool/"0.bin").samefile(seed/"replay/0.bin")
    (ck/"pool_004000").symlink_to(os.path.relpath(pool,ck),target_is_directory=True)
    link = groups[key[0]] / seed.name
    assert link.is_symlink() and link.resolve() == original
    temp = link.with_suffix(".numpy0")
    temp.symlink_to(os.path.relpath(seed,link.parent),target_is_directory=True)
    temp.replace(link)
    j.update(status="running",first_update=datetime.now().isoformat(),first_packing_s=row["packing_s"])
    dispatch.save(STATE,data)
    log("HEALTHY",key,j["pid"],row["update"],row["env_steps"],row["segments"],row["packing_s"])


def main():
    """接替已无排队任务的旧控制器，保持每路原卡，照原计划归并与绘图。"""
    preflight()
    if sys.argv[1:] != ["--run"]:
        return
    shutil.copyfile(STATE,HERE/"original.json")
    os.kill(data["controller"],signal.SIGTERM)
    data.update(controller=os.getpid(),control_dir=str(HERE))
    (CONTROL/"controller.pid").write_text(str(os.getpid())+"\n")
    dispatch.save(STATE,data)
    log("CONTROLLER",os.getpid(),"waiting for 4000")
    processes = {}
    waiting = set(jobs)
    finishes = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        while waiting or processes:
            for key in list(waiting):
                j = jobs[key]
                try:
                    if j["status"] == "running":
                        ck = seed_path(j)/"checkpoints"
                        if (ck/"latest.pt").is_file() and not (ck/"best.tmp").exists():
                            stop_at_checkpoint(key)
                        elif not alive(j["pid"]):
                            raise RuntimeError("未到断点原任务已退出")
                    elif j["status"] == "switching":
                        if not any(alive(pid) for pid in [j["pid"],*j["resume"]["old_workers"]]):
                            processes[key] = restart(key)
                            waiting.remove(key)
                except Exception:
                    traceback.print_exc()
                    log("HANDOFF_ERROR",key)
                    jobs[key]["status"] = "handoff_error"
                    dispatch.save(STATE,data)
                    waiting.discard(key)
            for key,proc in list(processes.items()):
                j = jobs[key]
                code = proc.poll()
                if code is None:
                    if j["status"] == "resuming":
                        try:
                            publish(key)
                        except Exception:
                            traceback.print_exc()
                            log("VERIFY_ERROR",key)
                            j["status"] = "verify_error"
                            dispatch.save(STATE,data)
                    continue
                del processes[key]
                ok = code==0 and j["status"]=="running"
                j.update(status="done" if ok else "failed",exit=code,ended=datetime.now().isoformat())
                (Path(j["job"])/"exit").write_text(str(code))
                log("EXIT",key,code)
                dispatch.save(STATE,data)
                group = key[0]
                if all(jobs[group+str(n)]["status"]=="done" for n in (10,11,12)):
                    finishes[group] = pool.submit(dispatch.finish_group,groups[group])
            switching = waiting or any(j["status"]=="resuming" for j in jobs.values())
            time.sleep(.1 if switching else 2)
        for group,future in finishes.items():
            future.result()
            log("FINISH",group,groups[group]/"finish.json")
    if len(finishes)!=4:
        sys.exit(1)


if __name__ == "__main__":
    main()


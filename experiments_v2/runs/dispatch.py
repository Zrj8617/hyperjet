"""按物理卡动态补位改派版四组训练，组内齐备后串行核对和绘图。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

SOURCE = Path(__file__).resolve().parents[2]
CONTROL = SOURCE.parent
ROOT = CONTROL.parents[2]
RUNS = ROOT / "output/runs"
BROWSE = ROOT / "experiments_v2/runs/browse.py"
PYTHON = sys.executable
MODES = {"A": ("raw", "action"), "B": ("raw", "owner"),
         "C": ("train", "action"), "D": ("train", "owner")}
ORDER = "C10 D10 B10 C11 D11 A10 B11 A11 C12 B12 A12 D12".split()
CARDS = (3, 1, 2, 0, 4, 6)
JOBS_PER_CARD = 2
GIB = 1024**3


def save(path, data):
    """原子写入控制状态。"""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def create_runs():
    """登记组级浏览链接，实体路径在整个训练期间固定。"""
    spec = importlib.util.spec_from_file_location("browse", BROWSE)
    browse = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(browse)
    groups = {}
    stamp = datetime.now().strftime("%m%d")
    for group, (mode, avg) in MODES.items():
        net = "NNM" if mode == "raw" else "MMM"
        for suffix in ["", *"bcdefghijklmnopqrstuvwxyz"]:
            run = RUNS / f"s3-{net}-replay-energy-v1-{avg}-99_{stamp}{suffix}"
            if not run.exists():
                break
        run.mkdir()
        (run / ".jobs").mkdir()
        browse.add_run(run)
        (run / "config").symlink_to(".jobs/10/config", target_is_directory=True)
        for seed in (10, 11, 12):
            (run / f"seed{seed}").symlink_to(f".jobs/{seed}/seed{seed}", target_is_directory=True)
        groups[group] = run
    return groups


def launch(run, key, gpu):
    """每路独占配置、worker 清单、日志、回放池和断点。"""
    mode, avg = MODES[key[0]]
    seed = key[1:]
    job = run / ".jobs" / seed
    job.mkdir()
    args = [PYTHON, "-B", str(BROWSE), "--launch", PYTHON, "-u", "-B",
            str(SOURCE / "experiments_v2/runs/online.py"), "--output", str(job),
            "--seed", seed, "--device", "cuda", "--reward-mode", "v1",
            "--observation-mode", mode, "--placement-average", avg,
            "--num-envs", "5", "--initial-episodes", "2", "--buffer-capacity", "1000000",
            "--batch-size", "5", "--sequence-length", "128", "--ppo-epochs", "5",
            "--num-mini-batch", "1", "--total-cycles", "64000", "--eval-every", "2000",
            "--checkpoint-every", "4000", "--evaluation-seed", "1", "--evaluation-episodes", "10"]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    with (job / "run.log").open("w") as log:
        p = subprocess.Popen(args, cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT)
    info = dict(key=key, pid=p.pid, gpu=gpu, seed=int(seed), command=args,
                started=datetime.now().isoformat(), job=str(job), status="running")
    save(job / "launch.json", info)
    print("START", key, gpu, p.pid, job, flush=True)
    return p, info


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
    assert updates == 64000 and row["kind"] == "run_timing" and row["env_steps"] == 322000
    assert evaluations == list(range(2000, 64001, 2000))
    assert episodes == [(n, 1, i) for n in evaluations for i in range(10)]
    assert last["evaluation"]["env_steps"] == 322000
    ck = path / "checkpoints"
    assert len(list(ck.glob("checkpoint_*.pt"))) == 16
    for name in ("best.pt", "latest.pt"):
        assert (ck / name).stat().st_size
    for n in range(4000, 64001, 4000):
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


def free_cards(active):
    """先给每张卡分一路，再按可用显存分配第二路。"""
    data = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free",
                                    "--format=csv,noheader,nounits"], text=True)
    free = dict(tuple(map(int, line.split(","))) for line in data.splitlines())
    used = [gpu for gpu, proc in active.values()]
    slots = {gpu: min(JOBS_PER_CARD, used.count(gpu) + free[gpu] // 2048) for gpu in CARDS}
    return [gpu for n in range(JOBS_PER_CARD) for gpu in CARDS if used.count(gpu) <= n < slots[gpu]]


def check_space(running, pending, jobs):
    """按全批预计 90 GiB 扣除运行中各路已写数据，避免重复计算池快照。"""
    remaining = 7.5 * len(pending)
    for key in running:
        used = int(subprocess.check_output(["du", "-sB1", jobs[key]["job"]]).split()[0]) / GIB
        remaining += max(0, 7.5-used)
    free = shutil.disk_usage(RUNS).free / GIB
    print("DISK GiB", free, "remaining estimate", remaining, flush=True)
    return free >= remaining


def main():
    """按任务记录进程，同卡多路独立收尾，串行绘图。"""
    groups = create_runs()
    jobs = {key: dict(status="queued") for key in ORDER}
    pending = ORDER.copy()
    running, failures, finishes = {}, set(), {}
    paused = None
    state = dict(controller=os.getpid(), groups={k:str(v) for k,v in groups.items()},
                 jobs=jobs, pending=pending)
    with ThreadPoolExecutor(max_workers=1) as pool:
        while pending or running:
            changed = False
            for key, (gpu, proc) in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                del running[key]
                changed = True
                job = Path(jobs[key]["job"])
                jobs[key].update(status="failed" if code else "done", exit=code, ended=datetime.now().isoformat())
                (job / "exit").write_text(str(code))
                print("EXIT", key, code, flush=True)
                if code:
                    error = (job / "run.log").read_text().strip().splitlines()
                    reason = error[-1] if error else str(code)
                    if reason in failures or "No space left" in reason:
                        paused = reason
                    failures.add(reason)
                g = key[0]
                if all(jobs[g+str(n)]["status"] == "done" for n in (10, 11, 12)):
                    finishes[g] = pool.submit(finish_group, groups[g])
            if pending and not paused:
                cards = free_cards(running)
                if cards and not check_space(running, pending, jobs):
                    paused = "disk"
                if not paused:
                    for gpu in cards[:len(pending)]:
                        key = pending.pop(0)
                        proc, jobs[key] = launch(groups[key[0]], key, gpu)
                        running[key] = (gpu, proc)
                        changed = True
            if changed or paused or not running:
                state["paused"] = paused
                save(CONTROL / "state.json", state)
            if paused and not running:
                break
            if running or pending:
                time.sleep(20 if pending else 2)
        for group, future in finishes.items():
            future.result()
            print("FINISH", group, groups[group] / "finish.json", flush=True)
    if paused or failures:
        sys.exit(1)


if __name__ == "__main__":
    main()

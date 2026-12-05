"""按独立计划或既有G0队列调度训练和绘图收尾。"""

import importlib.util
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/runs/g0_2x2x2_400_relay_1130"
CAPACITY = 4
GPUS = (0, 1, 2)
MIN_MEMORY = 20 * 2**30


def estimate_memory(jobs):
    """按同类网络的历史进程内存峰值估算下一路占用。"""
    peaks = {}
    for job in jobs:
        path = Path(job["output"]) / f"seed{job['seed']}/metrics.jsonl"
        if not path.exists():
            continue
        for line in path.read_bytes().split(b"\n")[:-1]:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind") != "update":
                continue
            peak = row["parent_peak_rss_mb"] + row["workers_peak_rss_mb_sum"]
            peaks[job["code"]] = max(peaks.get(job["code"], 0), peak * 2**20)
    return {code: (math.ceil(value / core.GIB) + 1) * core.GIB
            for code, value in peaks.items()}


def choose_gpu(jobs):
    """优先选择当前任务较少且有足够显存的原有GPU。"""
    counts = {gpu: sum(job["status"] == "running" and job.get("gpu") == gpu for job in jobs)
              for gpu in GPUS}
    for gpu in sorted(GPUS, key=lambda gpu: (counts[gpu], gpu)):
        if counts[gpu] >= 2:
            continue
        free = int(subprocess.check_output([
            "nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ], text=True).strip())
        if free >= 6144:
            return gpu
    return None


def verify_results(state, plan):
    """沿用原队列在全部完成后的统一验收。"""
    state["phase"] = "verification"
    state["verification"] = dict(status="running", started_at=core.timestamp(),
                                 output=plan["verification_output"])
    core.save(state)
    core.event("verification_started", cases=24, output=plan["verification_output"])
    with (OUT / "verify.log").open("w") as log:
        process = subprocess.Popen(
            [core.PYTHON, "-B", str(OUT / "verify.py")], cwd=ROOT,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                     OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                     NUMEXPR_NUM_THREADS="1",
                     CUDA_VISIBLE_DEVICES=""),
        )
        state["verification"]["pid"] = process.pid
        core.save(state)
        code = process.wait()
    state["verification"].update(status="completed" if code == 0 else "failed",
                                 returncode=code, finished_at=core.timestamp())
    state["phase"] = "completed" if code == 0 else "verification_failed"
    core.save(state)
    core.event(state["phase"], verification_returncode=code)


def main():
    """只暂停旧调度器，保留训练PID与原队列顺序。"""
    global previous, core
    spec = importlib.util.spec_from_file_location("relay_previous", OUT / "gpu1.py")
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    core = previous.core
    initial = json.loads((OUT / "state.json").read_text())
    old_pid = initial["pid"]
    assert old_pid != os.getpid() and not initial["dispatch_stopped"]
    command = Path(f"/proc/{old_pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    assert str(OUT / "gpu1.py") in command
    assert not any(job["status"] == "failed" for job in previous.all_jobs(initial))
    estimates = estimate_memory(previous.all_jobs(initial))
    os.kill(old_pid, signal.SIGSTOP)
    time.sleep(0.2)
    adopted = False
    try:
        state = json.loads((OUT / "state.json").read_text())
        assert state["pid"] == old_pid
        (OUT / "state_before_capacity_1202.json").write_text(json.dumps(state, ensure_ascii=False, indent=2))
        active, old_parents = {}, {old_pid}
        for job in previous.all_jobs(state):
            if job["status"] != "running":
                continue
            fields = Path(f"/proc/{job['pid']}/stat").read_text().rsplit(") ", 1)[1].split()
            parent = int(fields[1])
            old_parents.add(parent)
            active[job["id"]] = dict(
                process=previous.attach.ExistingProcess(job["pid"], parent),
                stream=Path(job["log"]).open("a"), log_offset=0, log_tail="",
                metrics_offset=0, metrics_tail="",
            )
        adopted_jobs = set(active)
        plan = json.loads((OUT / "queue.json").read_text())
        plan.update(max_parallel=CAPACITY, gpus=list(GPUS))
        (OUT / "queue.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
        state.update(pid=os.getpid(), previous_coordinator_pid=old_pid,
                     controller=str(Path(__file__).resolve()), capacity=CAPACITY, gpus=list(GPUS),
                     manual_only=False, phase="training", dispatch_stopped=False,
                     stop_reason=None, waiting_for=None, expected_job_memory_by_code=estimates)
        state.pop("expected_job_memory_bytes", None)
        core.event("four_lane_relay_restored", pid=os.getpid(), previous_pid=old_pid,
                   adopted_jobs=sorted(active), capacity=CAPACITY, gpus=list(GPUS),
                   memory_estimates=estimates, min_available_bytes=MIN_MEMORY,
                   reason="剩余任务只有四个不同实验根目录；同类峰值加1GiB，启动后保留20GiB")
        core.save(state)
        adopted = True
        while True:
            if core.shutil.disk_usage("/data2").free < 20 * core.GIB:
                core.stop_dispatch(state, "磁盘剩余小于20 GiB")
            for job in previous.all_jobs(state):
                if job["id"] not in active:
                    continue
                runtime = active[job["id"]]
                core.scan(job, runtime, state)
                code = runtime["process"].poll()
                if code is None:
                    continue
                core.scan(job, runtime, state)
                runtime["stream"].close()
                job.update(returncode=code, finished_at=core.timestamp(),
                           elapsed_s=time.time() - job["started_time"] + job.get("prior_elapsed_s", 0))
                checkpoint = Path(job["output"]) / f"seed{job['seed']}/checkpoints/checkpoint_0400.pt"
                complete = (code == 0 and job.get("latest_update") == 400
                            and job.get("latest_evaluation", {}).get("update") == 400
                            and checkpoint.is_file())
                job["status"] = "completed" if complete else "failed"
                if not complete:
                    core.stop_dispatch(state, f"退出码{code}或缺少400次最终产物", job["id"])
                core.event(job["status"], id=job["id"], pid=job["pid"], gpu=job["gpu"],
                           returncode=code, elapsed_s=job["elapsed_s"])
                del active[job["id"]]
            if old_parents and not any(job["id"] in adopted_jobs and job["status"] == "running"
                                       for job in previous.all_jobs(state)):
                previous.retire(old_parents)
                old_parents.clear()
            state["waiting_for"] = None
            while not state["dispatch_stopped"] and len(active) < CAPACITY:
                job = previous.choose_job(previous.all_jobs(state))
                if job is None:
                    break
                reserve = estimates[job["code"]]
                if core.available_memory() - reserve < MIN_MEMORY:
                    state["waiting_for"] = f"等待内存：{job['id']}预计{reserve / core.GIB:.0f}GiB，启动后保留20GiB"
                    break
                gpu = choose_gpu(previous.all_jobs(state))
                if gpu is None:
                    state["waiting_for"] = "等待原GPU0/1/2空余显存达到6GiB"
                    break
                seed_output = Path(job["output"]) / f"seed{job['seed']}"
                if seed_output.exists():
                    core.stop_dispatch(state, f"待启动目录已存在：{seed_output}", job["id"])
                    break
                active[job["id"]] = core.start(job, gpu, state)
            running = [job for job in previous.all_jobs(state) if job["status"] == "running"]
            assert len(running) <= CAPACITY and len({job["name"] for job in running}) == len(running)
            core.save(state)
            if not active and (state["dispatch_stopped"] or all(job["status"] == "completed"
                                                               for job in previous.all_jobs(state))):
                break
            time.sleep(2)
        if state["dispatch_stopped"]:
            state["phase"] = "stopped"
            core.save(state)
            return
        verify_results(state, plan)
    except Exception:
        if not adopted:
            os.kill(old_pid, signal.SIGCONT)
        raise


class ExistingProcess:
    """读取被暂停协调器保留的训练进程及真实退出码。"""

    def __init__(self, pid):
        """保存接管训练的进程号。"""
        self.pid = pid

    def poll(self):
        """从Linux进程状态读取存活状态或尚未被父进程回收的退出码。"""
        fields = Path(f"/proc/{self.pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return os.waitstatus_to_exitcode(int(fields[49])) if fields[0] == "Z" else None


def update_job_date(job, stamp):
    """首次启动按实际月日命名，固定命名或续训保留实验名。"""
    if job.get("fixed_name") or "--resume" in job["command"]:
        return
    previous = job["name"]
    current = previous.rsplit("_", 1)[0] + "_" + stamp
    job["name"] = current
    job["output"] = str(Path(job["output"]).with_name(current))
    for field in ("command", "plot_command", "summary_plot_command"):
        if field in job:
            job[field] = [arg.replace(previous, current) for arg in job[field]]


def wait_for_previous(plan, state, save, event):
    """等待前一组训练和绘图收尾，失败时停止本组派发。"""
    source = plan.get("after")
    if source is None:
        return True
    state.update(phase="waiting", waiting_for=source)
    event("waiting", source=source)
    while True:
        previous = json.loads(Path(source).read_text())
        completed = sum(job["status"] == "completed" for job in previous["jobs"])
        state["predecessor"] = dict(path=source, phase=previous["phase"],
                                    completed=completed, total=len(previous["jobs"]))
        if previous["phase"] == "completed" and completed == len(previous["jobs"]):
            state.update(phase="training", waiting_for=None)
            save()
            event("predecessor_completed", source=source, jobs=completed)
            return True
        if previous.get("dispatch_stopped") or previous["phase"] in ("stopped", "failed"):
            state.update(phase="dependency_failed", dispatch_stopped=True)
            save()
            event("dependency_failed", source=source)
            return False
        save()
        time.sleep(30)


def run_plan(path, adopt=False, nice=None):
    """执行独立队列，按实测内存逐路补位，并在完成后串行绘图。"""
    plan = json.loads(path.read_text())
    output = path.parent
    state = dict(pid=os.getpid(), phase="training", jobs=plan["jobs"], groups={},
                 dispatch_stopped=False, started_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
    active = {}
    held_parents = []
    adopted_jobs = set()
    if adopt:
        state = json.loads((output / "state.json").read_text())
        prior_pid = state["pid"]
        os.kill(prior_pid, signal.SIGSTOP)
        state = json.loads((output / "state.json").read_text())
        held_parents = list(state.get("held_parents", []))
        if state.get("held_parent") is not None:
            held_parents.append(state.pop("held_parent"))
        held_parents = sorted(set(held_parents + [prior_pid]))
        state.update(pid=os.getpid(), held_parents=held_parents)
        for job in state["jobs"]:
            if job["status"] == "running":
                job["update_seconds"] = []
                adopted_jobs.add(job["code"])
                active[job["code"]] = dict(process=ExistingProcess(job["pid"]),
                                           stream=Path(job["log"]).open("a"), offset=0, tail=b"")
        parents = {int(Path(f"/proc/{runtime['process'].pid}/stat").read_text().rsplit(") ", 1)[1].split()[1])
                   for runtime in active.values()}
        for parent in list(held_parents):
            if parent not in parents:
                os.kill(parent, signal.SIGTERM)
                os.kill(parent, signal.SIGCONT)
                held_parents.remove(parent)
        state["held_parents"] = held_parents

    def save():
        state["updated_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
        target = output / "state.json"
        temporary = output / "state.tmp"
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        temporary.replace(target)

    def event(kind, **fields):
        with (output / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                                         kind=kind, **fields), ensure_ascii=False) + "\n")

    def plot(command, log):
        with log.open("w") as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="",
                                                OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                                MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                                                PYTHONDONTWRITEBYTECODE="1"))
            return process.wait()

    save()
    event("started", pid=os.getpid(), capacity=plan["capacity"])
    if not wait_for_previous(plan, state, save, event):
        return
    while True:
        state["capacity"] = json.loads(path.read_text())["capacity"]
        for job in state["jobs"]:
            if job["code"] not in active:
                continue
            runtime = active[job["code"]]
            metrics = Path(job["output"]) / f"seed{job['seed']}/metrics.jsonl"
            if metrics.exists():
                with metrics.open("rb") as stream:
                    stream.seek(runtime["offset"])
                    data = runtime["tail"] + stream.read()
                    runtime["offset"] = stream.tell()
                lines = data.split(b"\n")
                runtime["tail"] = lines.pop()
                for line in lines:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("kind") == "update":
                        job["latest_update"] = row["update"]
                        job["latest_update_row"] = row
                        job.setdefault("update_seconds", []).append(row["sampling_s"] + row["update_s"])
                        peak = row["parent_peak_rss_mb"] + row["workers_peak_rss_mb_sum"]
                        job["observed_memory_bytes"] = math.ceil(peak * 2**20)
                        if row["invalid_placements"] or not all(
                            math.isfinite(row[name]) for name in
                            ("flight_policy_loss", "placement_policy_loss", "value_loss",
                             "flight_grad_norm", "placement_grad_norm", "critic_grad_norm")
                        ):
                            state["dispatch_stopped"] = True
                            job["health_error"] = "更新包含非法放置或非有限数值"
                    elif row.get("kind") == "evaluation":
                        job["latest_evaluation"] = row
            code = runtime["process"].poll()
            if code is None:
                continue
            runtime["stream"].close()
            checkpoint = Path(job["output"]) / f"seed{job['seed']}/checkpoints/checkpoint_0200.pt"
            complete = (code == 0 and job.get("latest_update") == 200
                        and job.get("latest_evaluation", {}).get("update") == 200 and checkpoint.is_file())
            job.update(status="completed" if complete else "failed", returncode=code,
                       finished_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
            del active[job["code"]]
            event(job["status"], code=job["code"], pid=job["pid"], returncode=code)
            if complete:
                job["plot_status"] = "running"
                save()
                result = plot(job["plot_command"], output / f"{job['code']}-plot.log")
                job["plot_status"] = "completed" if result == 0 else "failed"
                job["plot_returncode"] = result
                event("seed_plot", code=job["code"], returncode=result)
                if "summary_plot_command" in job:
                    result = plot(job["summary_plot_command"], output / f"{job['code']}-summary-plot.log")
                    job["summary_plot_status"] = "completed" if result == 0 else "failed"
                    job["summary_plot_returncode"] = result
                    event("summary_plot", code=job["code"], returncode=result)
            else:
                state["dispatch_stopped"] = True
        if held_parents and not (adopted_jobs & active.keys()):
            for parent in held_parents:
                os.kill(parent, signal.SIGTERM)
                os.kill(parent, signal.SIGCONT)
            state["held_parents"] = []
            held_parents = []
        for group in plan["groups"]:
            if group["mode"] in state["groups"]:
                continue
            members = [j for j in state["jobs"] if j["mode"] == group["mode"]]
            if all(j["status"] == "completed" for j in members):
                state["groups"][group["mode"]] = dict(status="running")
                save()
                command = list(group["command"])
                first, last = command.index("--run") + 1, command.index("--seed")
                command[first:last] = [j["output"] for j in members] + ([plan["reference"]] if plan.get("reference") else [])
                state["groups"][group["mode"]]["command"] = command
                result = plot(command, output / f"{group['mode']}-plot.log")
                state["groups"][group["mode"]].update(
                    status="completed" if result == 0 else "failed", returncode=result)
                event("group_plot", mode=group["mode"], returncode=result)
        running = [j for j in state["jobs"] if j["status"] == "running"]
        pending = [j for j in state["jobs"] if j["status"] == "queued"]
        state["waiting_for"] = None
        # 默认等首批更新后补位；整组启动计划直接补到并发上限。
        ready = plan.get("launch_together", False) or all(j.get("latest_update", 0) >= 1 for j in running)
        if pending and pending[0].get("after"):
            source = pending[0]["after"]
            dependency = json.loads(Path(source).read_text())
            if dependency.get("dispatch_stopped") or dependency["phase"] in ("stopped", "failed"):
                state["dispatch_stopped"] = True
                event("dependency_failed", code=pending[0]["code"], source=source)
            if dependency["phase"] != "completed" or not all(
                job["status"] == "completed" for job in dependency["jobs"]
            ):
                ready = False
                state["waiting_for"] = source
        if pending and ready and len(active) < state["capacity"] and not state["dispatch_stopped"]:
            job = pending[0]
            available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                                 if line.startswith("MemAvailable:"))) * 1024
            estimate = job["expected_memory_bytes"]
            observed = [j["observed_memory_bytes"] for j in state["jobs"]
                        if j["architecture"] == job["architecture"] and "observed_memory_bytes" in j]
            if observed:
                estimate = max(estimate, max(observed) + 2**30)
            state["memory_available_bytes"] = available
            gpu = None
            for candidate in sorted(job.get("gpus", plan["gpus"]), key=lambda g: sum(j.get("gpu") == g for j in running)):
                free = int(subprocess.check_output([
                    "nvidia-smi", "-i", str(candidate), "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits"], text=True).strip())
                if free >= plan["gpu_free_mb"]:
                    gpu = candidate
                    break
            if available - estimate < plan["memory_reserve_bytes"]:
                state["waiting_for"] = "等待内存释放"
            elif gpu is None:
                state["waiting_for"] = "等待GPU显存"
            else:
                update_job_date(job, datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%m%d"))
                target = Path(job["output"]) / f"seed{job['seed']}"
                if target.exists() and "--resume" not in job["command"]:
                    raise FileExistsError(target)
                stream = Path(job["log"]).open("a" if "--resume" in job["command"] else "w")
                command = job["command"]
                if nice is not None:
                    command = ["nice", "-n", str(nice), *command]
                process = subprocess.Popen(
                    command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                    stderr=subprocess.STDOUT, start_new_session=True,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1",
                             OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                             PYTHONUNBUFFERED="1",
                             PYTHONDONTWRITEBYTECODE="1"))
                active[job["code"]] = dict(process=process, stream=stream, offset=0, tail=b"")
                job.update(status="running", pid=process.pid, gpu=gpu,
                           started_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
                event("launched", code=job["code"], pid=process.pid, gpu=gpu, command=command)
        save()
        if not active and (not pending or state["dispatch_stopped"]):
            break
        time.sleep(2)
    state["phase"] = "stopped" if state["dispatch_stopped"] else "completed"
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--adopt", action="store_true")
    parser.add_argument("--nice", type=int, choices=range(20), metavar="0-19",
                        help="独立队列启动训练时的 nice 增量，例如 --nice 15")
    options = parser.parse_args()
    if options.plan is not None:
        run_plan(options.plan, options.adopt, options.nice)
    else:
        if options.nice is not None:
            parser.error("--nice 需要 --plan")
        main()

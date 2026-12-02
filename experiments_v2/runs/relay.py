"""接管既有G0训练，按同类任务实测内存继续四路接力。"""

import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/runs/g0_2x2x2_400_relay_1130"
spec = importlib.util.spec_from_file_location("relay_previous", OUT / "gpu1.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
core = previous.core
CAPACITY = 4
GPUS = (0, 1, 2)
MIN_MEMORY = 20 * core.GIB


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


if __name__ == "__main__":
    try:
        main()
    except Exception:
        core.event("relay_error", traceback=traceback.format_exc())
        raise

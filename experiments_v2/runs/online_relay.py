"""按已测安全并发数串行接力 NNM 与 HHM 两组正式实验。"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


class ExistingProcess:
    """接管仍由暂停控制器持有的训练，读取其真实退出状态。"""

    def __init__(self, pid):
        """保存已核对的训练PID。"""
        self.pid = pid

    def poll(self):
        """父进程暂不回收，使用Linux zombie退出码判断训练结果。"""
        path = Path(f"/proc/{self.pid}/stat")
        if not path.exists(): return 1
        fields = path.read_text().rsplit(")",1)[1].split()
        return os.waitstatus_to_exitcode(int(fields[49])) if fields[0] == "Z" else None

    def terminate(self):
        """仅终止接管的当前训练进程。"""
        if self.poll() is None: os.kill(self.pid,signal.SIGTERM)

    def wait(self):
        """等待训练正常退出并保留其退出码。"""
        while self.poll() is None: time.sleep(.1)
        return self.poll()


def main():
    """只有GPU验收和容量实测通过后才派发正式任务。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--capacity",type=Path,required=True)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--adopt",action="store_true")
    options = parser.parse_args()
    capacity = json.loads(options.capacity.read_text())
    if not capacity["gpu_validation_passed"]:
        parser.error("GPU全分支验收尚未通过")
    for arch in ("NNM","HHM"):
        if capacity[arch]["parallel"] < 1: parser.error(arch+"尚无安全并发档位")
    if capacity["HHM"]["estimated_hours"] > 24:
        parser.error("HHM预估超过24小时，停止派发")
    root = options.root
    control = root/"online_relay_1204"
    control.mkdir(parents=True,exist_ok=options.adopt)
    jobs=[]
    for arch in ("NNM","HHM"):
        for gamma,tag in ((.5,"05"),(.99,"99")):
            for seed in (10,11,12):
                name=f"online-{arch}-g{tag}-s{seed}_1204"
                jobs.append(dict(name=name,arch=arch,gamma=gamma,seed=seed,status="queued"))
    active={}
    held_parents = []
    if options.adopt:
        previous = json.loads((control/"state.json").read_text())
        jobs = previous["jobs"]
        held_parents = list(dict.fromkeys([previous["controller_pid"]]+previous.get("held_parents",[])+
                          ([previous["held_parent_pid"]] if previous.get("held_parent_pid") else [])))
        for job in jobs:
            if job["status"] == "running":
                process = ExistingProcess(job["pid"])
                active[process.pid] = process,job,Path(job["log"]).open("a")
        if not active: held_parents = []
    def write():
        (control/"state.json").write_text(json.dumps(dict(controller_pid=os.getpid(),held_parents=held_parents,parallel=json.loads(options.capacity.read_text())["parallel"],jobs=jobs),indent=2))
    def stop(signum,frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    write()
    def now(): return datetime.now().astimezone().isoformat()
    try:
        pending = [job for job in jobs if job["status"] == "queued"]
        while pending or active:
            capacity = json.loads(options.capacity.read_text())
            limit, gpus = capacity["parallel"], capacity["gpus"]
            for pid,(process,job,log) in list(active.items()):
                code = process.poll()
                if code is None: continue
                job.update(exit_code=code,end=now(),status="completed" if code==0 else "failed")
                log.close();del active[pid]
                if held_parents and not any(isinstance(p,ExistingProcess) for p,_,_ in active.values()):
                    for parent in held_parents: os.kill(parent,signal.SIGKILL)
                    held_parents.clear()
                if code == 0: job["plot_pending"] = True
                write()
            # 同根目录全部训练结束后串行绘图，不与训练写入交叉。
            for job in jobs:
                if not job.get("plot_pending"): continue
                if any(j.get("group",j["name"])==job.get("group",job["name"]) and j["status"] in ("running","queued") for j in jobs): continue
                output = root/job["name"]
                cmd = [sys.executable,"-B",str(options.source/"experiments_v2/runs/plot.py"),
                       "--run",str(output),"--seed",str(job["seed"]),"--output",str(output/"figures"/f"seed{job['seed']}")]
                with (control/(job["name"]+f"-s{job['seed']}-plot.log")).open("w") as log:
                    job["plot_exit_code"] = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
                job["plot_pending"] = False;write()
            while pending and len(active) < limit and capacity.get("dispatch_enabled",True):
                job = pending.pop(0)
                arch = job["arch"]
                if job.get("group"):
                    previous = next((j for j in jobs if j.get("group")==job["group"] and j.get("start")),None)
                    job["name"] = previous["name"] if previous else job["group"]+"_"+datetime.now().strftime("%m%d")
                gpu = min(gpus,key=lambda g:sum(j["gpu"]==g for _,j,_ in active.values()))
                output = root/job["name"]
                cmd = ["nice","-n","15",sys.executable,"-B","-u",str(options.source/"experiments_v2/runs/online.py"),
                       "--output",str(output),"--device","cuda","--total-cycles","1280","--eval-every","32",
                       "--flight","actor","--placement","actor","--critic","mlp","--seed",str(job["seed"]),
                       "--gamma",str(job["gamma"]),"--reward-mode",job.get("reward_mode","delay"),"--expected-arrivals","19.5",
                       "--delay-count","60","--flight-energy-ref","960",
                       "--flight-encoder","hgnn" if arch=="HHM" else "mlp",
                       "--placement-actor","hgnn" if arch=="HHM" else "mlp",
                       "--observation-mode","train" if arch=="HHM" else "raw","--no-tf32"]
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
                path = control/(job["name"]+f"-s{job['seed']}.log")
                log = path.open("w")
                process = subprocess.Popen(cmd,cwd=options.source,env=env,stdout=log,stderr=subprocess.STDOUT)
                job.update(status="running",pid=process.pid,gpu=gpu,start=now(),command=cmd,log=str(path))
                active[process.pid] = process,job,log;write()
            if active: time.sleep(5)
    finally:
        for process,job,log in active.values():
            if process.poll() is None: process.terminate()
        for process,job,log in active.values():
            process.wait();log.close();job.update(status="interrupted",end=now())
        write()


if __name__ == "__main__": main()

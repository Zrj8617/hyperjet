"""保留正式训练背景负载，实测统一接力上限并释放待派发任务。"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    """逐档用HHM重负载检查并发，最多覆盖本批24个任务。"""
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--capacity",type=Path,required=True)
    parser.add_argument("--gpus",type=int,nargs="+",default=[3,4,6,0,1,2,5])
    parser.add_argument("--candidates",type=int,nargs="+",default=[6,8,12,16,20,24])
    options=parser.parse_args()
    root=options.output
    root.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).resolve().parents[2]
    state=dict(pid=os.getpid(),phase="pressure",stages=[],background="existing six NNM continue",safe_parallel=None)
    active=[]
    def write():
        state["time"]=datetime.now().astimezone().isoformat()
        (root/"state.json").write_text(json.dumps(state,indent=2))
    def resources():
        return dict(load=os.getloadavg(),cpu=subprocess.check_output(["vmstat","1","2"],text=True),
                    memory=subprocess.check_output(["free","-b"],text=True),
                    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader"],text=True))
    def interrupted(signum,frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    best=None
    try:
        for count in options.candidates:
            stage=dict(parallel=count,start=datetime.now().astimezone().isoformat(),before=resources(),jobs=[])
            state["stages"].append(stage);write()
            release=root/f"release-{count}"
            active=[]
            for index in range(count):
                gpu=options.gpus[index%len(options.gpus)]
                output=root/f"p{count}-{index}"
                cmd=["nice","-n","15",sys.executable,"-B","-u",str(source/"experiments_v2/checks/online.py"),
                     "--device","cuda","--benchmark","HHM","--reward-mode","energy" if index%2 else "delay",
                     "--cycles","5","--hold",str(release),"--output",str(output)]
                path=root/f"p{count}-{index}.log"
                log=path.open("w")
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
                process=subprocess.Popen(cmd,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
                job=dict(pid=process.pid,gpu=gpu,output=str(output),log=str(path),command=cmd)
                active.append((process,job,log));stage["jobs"].append(job);write()
                time.sleep(2)
            failure=None
            while not all((Path(job["output"])/"ready.json").exists() for _,job,_ in active):
                time.sleep(10)
                stage.setdefault("samples",[]).append(resources());write()
                if any(process.poll() is not None for process,_,_ in active):
                    failure="probe failed before five-cycle measurement";break
                cpu=stage["samples"][-1]["cpu"].splitlines()[-1].split()
                if int(cpu[0])>os.cpu_count()*1.5 and int(cpu[14])<5:
                    failure="severe CPU queue competition";break
            if not failure:
                measured=[json.loads((Path(job["output"])/"ready.json").read_text()) for _,job,_ in active]
                stage["measurements"]=measured
                stage["taus"]=[d["tau"] for d in measured]
                stage["estimated_hours"]=[d["tau"]*255960/3600+1 for d in measured]
                stage["throughput"]=sum(1/d["tau"] for d in measured)
                if max(stage["estimated_hours"])>24:
                    failure="HHM estimated over 24h including one-hour evaluation allowance"
            stage["failure"]=failure
            # 容量探针仅保存计时，不冒充正式实验；SIGTERM走runner.close回收worker。
            for process,job,log in active:
                if process.poll() is None:process.terminate()
            for process,job,log in active:
                job["exit_code"]=process.wait();log.close()
            active=[]
            stage["end"]=datetime.now().astimezone().isoformat();stage["after"]=resources();write()
            if failure:break
            if best is not None and stage["throughput"] <= best["throughput"]:
                stage["failure"]="throughput no longer improves";break
            best=stage
            state["safe_parallel"]=count;write()
        if best is None:
            state.update(phase="stopped",reason="no larger common HHM capacity passed; dispatch remains paused")
        else:
            capacity=json.loads(options.capacity.read_text())
            capacity.update(parallel=best["parallel"],gpus=options.gpus,dispatch_enabled=True)
            for arch in ("NNM","HHM"):
                capacity[arch]["parallel"]=best["parallel"]
                capacity[arch]["gpus"]=options.gpus
            capacity["HHM"]["estimated_hours"]=max(best["estimated_hours"])
            options.capacity.write_text(json.dumps(capacity,indent=2))
            state.update(phase="released",safe_parallel=best["parallel"],reason="same common limit applied to running and relay admission")
        write()
    finally:
        for process,job,log in active:
            if process.poll() is None:process.terminate()
        for process,job,log in active:
            process.wait();log.close()
        write()


if __name__ == "__main__": main()

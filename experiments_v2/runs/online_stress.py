"""当前负载下分档短测在线回放吞吐，并按门禁启动接力。"""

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
    """等待本轮GPU验收结果，再逐档压测，保留原始资源与计时。"""
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-root",type=Path,required=True)
    parser.add_argument("--run-root",type=Path,required=True)
    parser.add_argument("--validation-report",type=Path,required=True)
    parser.add_argument("--gpus",type=int,nargs="+",default=[3,1,2,0])
    parser.add_argument("--cycles",type=int,default=5)
    options=parser.parse_args()
    root=options.check_root
    source=Path(__file__).resolve().parents[2]
    state=dict(pid=os.getpid(),phase="gpu_validation",stages=[],formal_queue_started=False)
    active=[]
    def write():
        state["time"]=datetime.now().astimezone().isoformat()
        (root/"stress-state.json").write_text(json.dumps(state,indent=2))
    def resources():
        values=dict(time=datetime.now().astimezone().isoformat(),load=os.getloadavg())
        for key,cmd in (("memory",["free","-b"]),("cpu",["vmstat","1","2"]),
                        ("gpu",["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader"])):
            values[key]=subprocess.check_output(cmd,text=True)
        return values
    def stop(signum,frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    write()
    try:
        while not (root/"generic-gpu-exit.json").exists(): time.sleep(5)
        result=json.loads((root/"generic-gpu-exit.json").read_text())
        if result["exit_code"] != 0:
            state.update(phase="stopped",reason="GPU engineering validation failed")
            write();return
        validation=json.loads(options.validation_report.read_text())
        if len(validation["checks"]) != 8 or not all(v["pass_"] and v["workers_reaped"] for v in validation["checks"].values()):
            state.update(phase="stopped",reason="GPU engineering branches incomplete")
            write();return
        capacity=dict(gpu_validation_passed=True)
        for arch in ("NNM","HHM"):
            stages=[]
            for parallel in range(1,5):
                stage=dict(arch=arch,parallel=parallel,start=datetime.now().astimezone().isoformat(),before=resources(),jobs=[])
                state.update(phase="pressure",arch=arch,parallel=parallel)
                state["stages"].append(stage);write()
                active=[]
                for index in range(parallel):
                    gpu=options.gpus[index%len(options.gpus)]
                    output=root/f"pressure-{arch}-{parallel}-{index}"
                    log_path=root/f"pressure-{arch}-{parallel}-{index}.log"
                    cmd=["nice","-n","15",sys.executable,"-B","-u",str(source/"experiments_v2/checks/online.py"),
                         "--device","cuda","--benchmark",arch,"--cycles",str(options.cycles),"--output",str(output)]
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
                    log=log_path.open("w")
                    process=subprocess.Popen(cmd,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
                    job=dict(pid=process.pid,gpu=gpu,output=str(output),log=str(log_path),command=cmd)
                    stage["jobs"].append(job);active.append((process,job,log));write()
                while any(process.poll() is None for process,_,_ in active):
                    time.sleep(10)
                    snapshot=resources()
                    stage.setdefault("samples",[]).append(snapshot);write()
                    failed=[job for process,job,_ in active if process.poll() not in (None,0)]
                    # 只依据本轮真实退出与OOM停顿，不触碰外部任务。
                    if failed:
                        state.update(phase="stopped",reason="pressure worker failed",failed=failed)
                        write();return
                    cpu=snapshot["cpu"].splitlines()[-1].split()
                    if len(cpu)>15 and int(cpu[0])>os.cpu_count()*1.5 and int(cpu[14])<5:
                        state.update(phase="stopped",reason="severe CPU queue competition")
                        write();return
                results=[]
                for process,job,log in active:
                    job["exit_code"]=process.wait();log.close()
                    if job["exit_code"] != 0:
                        state.update(phase="stopped",reason="pressure process failed");write();return
                    measured=json.loads((Path(job["output"])/"report.json").read_text())["checks"][arch]
                    job["measurement"]=measured;results.append(measured)
                active=[]
                stage["after"]=resources()
                stage["end"]=datetime.now().astimezone().isoformat()
                stage["taus"]=[r["timing"]["elapsed_s"] for r in results]
                stage["throughput_steps_per_s"]=sum(1/t for t in stage["taus"])
                # 固定评估使用CPU独立环境，按本轮真实评估耗时计入全程预估。
                stage["estimated_hours"]=[r["timing"]["elapsed_s"]*255960/3600+r["evaluation_seconds"]*40/3600 for r in results]
                stages.append(stage);write()
                if arch=="HHM" and max(stage["estimated_hours"])>24:
                    state.update(phase="stopped",reason="HHM single run estimated over 24h")
                    write();return
            best=max(stages,key=lambda s:s["throughput_steps_per_s"])
            capacity[arch]=dict(parallel=best["parallel"],gpus=options.gpus[:best["parallel"]],
                                estimated_hours=max(best["estimated_hours"]))
        (root/"measured-capacity.json").write_text(json.dumps(capacity,indent=2))
        cmd=["nice","-n","15",sys.executable,"-B",str(source/"experiments_v2/runs/online_relay.py"),
             "--source",str(source),"--root",str(options.run_root),"--capacity",str(root/"measured-capacity.json")]
        with (root/"formal-relay.log").open("w") as log:
            relay=subprocess.Popen(cmd,cwd=source,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state.update(phase="formal",formal_queue_started=True,controller_pid=relay.pid,command=cmd,capacity=capacity)
        write()
    finally:
        for process,job,log in active:
            if process.poll() is None: process.terminate()
        for process,job,log in active:
            process.wait();log.close()
        write()


if __name__ == "__main__": main()

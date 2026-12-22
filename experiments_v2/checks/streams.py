"""独立复算双头损失，对齐固定评估和第一批断点后的训练记录。"""

import json
from pathlib import Path
import pickle
import sys
from unittest.mock import patch

import numpy as np


def check_terms(batch, logged, row, average):
    """只使用实际前向的原始概率、熵样本和行为分母，按 NumPy 双精度重算。"""
    import torch

    def array(x):
        return x.cpu().numpy().astype(float)

    owners = batch["owners"].cpu().numpy()
    counts = np.bincount(owners)
    evidence = dict(z=array(logged["z"]),std=array(logged["std"]))
    for head in ("flight","placement"):
        logs,entropy = [array(torch.cat(xs)).ravel() for xs in zip(*logged[head])]
        old = array(batch[head+"_log_probs"]).ravel()
        ratio = np.exp(logs-old)
        adv = array(batch[head+"_advantages"]).ravel()
        loss = -np.minimum(adv*ratio,adv*ratio.clip(.8,1.2))
        if head=="flight":
            r = np.linalg.norm(evidence["z"],axis=1)
            h = np.log(evidence["std"]*np.sqrt(2*np.pi*np.e)).sum(axis=1)
            h += np.log(np.tanh(r)/r)-2*np.log(np.cosh(r))
            np.testing.assert_allclose(entropy,h,atol=3e-6,rtol=1e-6)
        else:
            probs=array(torch.cat(logged["prob"]))
            h=-(probs*np.log(np.maximum(probs,1e-100))).sum(axis=1)
            np.testing.assert_allclose(entropy,h,atol=2e-6)
            np.testing.assert_allclose(logs,np.log(probs[np.arange(len(logs)),array(
                batch["placements"]).ravel().astype(int)]),atol=2e-6)
        evidence[head+"_log"]=logs
        evidence[head+"_entropy"]=entropy
        for name,x in (("loss",loss),("entropy",entropy),("clip",(ratio<.8)|(ratio>1.2))):
            expected = x.mean()
            if head=="placement" and average=="owner":
                expected=(np.bincount(owners,weights=x)[counts>0]/counts[counts>0]).mean()
            np.testing.assert_allclose(row[head+"_"+name],expected,atol=2e-6,rtol=2e-6)
    mean,var=[x.item() for x in logged["norm"]]
    v=array(logged["value"])
    pred=array(batch["value_preds"])
    target=(array(batch["returns"])-mean)/np.sqrt(var)
    error=np.maximum(abs(target-v),abs(target-pred-(v-pred).clip(-.2,.2)))
    loss=np.where(error<10,error**2/2,10*(error-5)).mean()
    np.testing.assert_allclose(row["value_loss"],loss,atol=2e-6,rtol=2e-6)
    evidence.update(value=v,mean=mean,variance=var)
    return evidence


def compare_runs(out):
    """对照断点后两批及其日志，运行用时和启动参数单列。"""
    from experiments_v2.checks.ppo import load
    from experiments_v2.checks.disk import compare

    left,right = out/"C",out/"resume"
    for n in (2,3):
        for filename in [f"batch{n}.pt",f"boundary{n}.pt",*[f"rng{n}_{j}.pt" for j in range(1,6)]]:
            compare(load(left/filename),load(right/filename),filename)
        for j in range(1,6):
            filename=f"heads{n}_{j}.npz"
            with np.load(left/filename) as a,np.load(right/filename) as b:
                compare(dict(a),dict(b),filename)
        print("exact batch, RNG, heads, parameters, sampler, Adam, ValueNorm, active records",n,flush=True)
    source=load(left/"seed7/checkpoints/checkpoint_000001.pt")
    for name in ("steps","metrics"):
        a,b=[(root/"seed7"/(name+".jsonl")).read_bytes() for root in (left,right)]
        cut=source[name+"_bytes"]
        assert a[:cut]==b[:cut] and cut<len(a)
        actual,other=([json.loads(line) for line in data.splitlines()] for data in (a,b))
        if name=="steps":
            assert len(actual)==len(other)==2015
            for j,row in enumerate(actual):
                assert (row["env_id"],row["episode"],row["local_episode"],row["slot"])==(
                    j%5,(j//1000)*5+j%5,j//1000,(j//5)%200)
                assert row["policy_version"]==max(0,j//5-400)
            compare(actual,other,name)
        else:
            for rows in (actual,other):
                assert not any(r["kind"].startswith("eval") for r in rows)
                assert [r["env_steps"] for r in rows if r["kind"]=="update"]==[2005,2010,2015]
                assert sum(r["kind"]=="prefill" for r in rows)==1
            assert other[-1]["start_update"]==1 and other[-1]["start_env_steps"]==2005
            def content(rows):
                return [{k:v for k,v in r.items() if not k.endswith("_s")} if r["kind"]=="update" else r
                        for r in rows if r["kind"] not in ("configuration","run_timing")]
            compare(content(actual),content(other),name)
        print(name,"prefix bytes",cut,"rows",len(actual),len(other))
    print("resume PASS differences=0 first=None max_abs=0")


def regression(out, old):
    """独立进程使用相同 C 权重，旧版生成参照，新版插入评估并试抽一次。"""
    import torch
    from experiments_v2.runs import online,worker
    from environment_v2.settings import load_settings
    from methods_v2.mappo import policy
    from disk import compare,external

    base=out.parent/("reference" if old else "env")
    sys.path.insert(0,str(base))
    for module in (online,worker,policy,sys.modules["environment_v2.settings"]):
        assert Path(module.__file__).is_relative_to(base),module.__file__
        print("import",module.__file__)
    state=torch.load(out/"C/seed7/checkpoints/checkpoint_000001.pt",map_location="cpu",weights_only=False)
    args=online.build_args(**state["args"])
    assert args.evaluation_seed==1 and args.evaluation_episodes==10
    settings=load_settings(base/"config")
    reports=[]
    actions=[]
    inputs=[]
    total=0

    def emit(row):
        nonlocal total
        if row["kind"]=="evaluation_step":
            j=total
            assert row["seed"]==1 and row["episode"]==j//1000*5+j%5 and row["slot"]==j//5%200
            item=(inputs.pop(0),actions.pop(0),row["episode"],row["slot"],row["reward"])
            if old:
                pickle.dump(item,stream,protocol=5)
            else:
                compare(item,pickle.load(stream),str(j))
            total+=1
            if total%200==0:
                print("fixed",total,flush=True)
        elif row["kind"]=="evaluation_episode":
            reports.append(row)

    if old:
        runner=online.OnlineRunner(settings,args,emit,parallel=False)
        runner.updates=1
        runner.train_steps=online.StepCounts(state["env_steps"],state["arrival_env_steps"],state["dag_arrivals"])
        for key in runner.modules:
            getattr(runner.policy,key).load_state_dict(state[key])
        runner.sync_policy()
        step=worker.Environment.step

        def record(env,action):
            inputs.append(external(env.env,env.snapshot.new_dags,env.snapshot.slot))
            return step(env,action)
        observer=patch.object(worker.Environment,"step",record)
    else:
        from experiments_v2.checks.ppo import capture,load
        runner=online.OnlineRunner(settings,args,emit,checkpoint=state,pool_dir=out/"eval_pool")
        before=capture(runner)
        compare(before,load(out/"C/boundary1.pt"))
        receive=runner.receive

        def collect(i):
            value=receive(i)
            frame=value.get("frame",value)
            if frame is not None:
                inputs.append(frame["external"])
            return value
        observer=patch.object(runner,"receive",collect)
    act=runner.sampler.act

    def deterministic(*args,**kwargs):
        assert kwargs["deterministic"]
        value=act(*args,**kwargs)
        actions.append(value[0])
        return value
    try:
        with (out/"fixed.pkl").open("wb" if old else "rb") as stream, observer, patch.object(
                runner.sampler,"act",deterministic):
            runner.evaluate()
            assert total==2000 and len(reports)==10 and not actions and not inputs
            if not old:
                assert not stream.read(1)
        (out/("old.json" if old else "current.json")).write_text(json.dumps(reports,allow_nan=False))
        if not old:
            compare(json.loads((out/"current.json").read_text()),json.loads((out/"old.json").read_text()))
            compare(capture(runner),before)
            assert runner.buffer.slot_count==2005
            runner.step(learn=False)
            expected=load(out/"C/boundary2.pt")
            after=capture(runner)
            for key in ("writing","frames","generators","actions","steps","offsets"):
                compare(after[key],expected[key],key)
            sample,stats=runner.buffer.sample(5,runner.rng,1)
            ref=load(out/"C/batch2.pt")["batch"]
            for key in sample:
                if key!="values":
                    compare(sample[key],ref[key],key)
            compare(runner.rng.bit_generator.state,expected["numpy"])
            assert runner.updates==1 and runner.env_steps==2010
            print("eval isolation PASS",stats["segments"],"additional updates=0")
        print("fixed PASS",base,total,len(reports))
    finally:
        runner.close()


if __name__=="__main__":
    mode, directory=sys.argv[1:]
    out=Path(directory)
    sys.path.insert(0,str(out.parent/("reference" if mode=="old" else "env")))
    if mode=="compare":
        compare_runs(out)
    else:
        regression(out,mode=="old")

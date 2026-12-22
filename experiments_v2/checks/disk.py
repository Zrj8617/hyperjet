"""独立核对磁盘轨迹、环境随机流、活动任务和训练断点。"""

from collections import Counter
from dataclasses import is_dataclass
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def compare(a, b, key=""):
    """按字段精确比对，出现分叉时给出路径、差异数和最大绝对误差。"""
    if is_dataclass(a) or isinstance(a, SimpleNamespace):
        return compare(vars(a), vars(b), key)
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (key, a.keys() ^ b.keys())
        for k in a:
            compare(a[k], b[k], f"{key}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), (key, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{key}/{i}")
    elif isinstance(a, np.ndarray) or hasattr(a, "detach"):
        if hasattr(a, "detach"):
            a, b = a.detach().cpu().numpy(), b.detach().cpu().numpy()
        assert a.shape == b.shape and a.dtype == b.dtype, (key, a.shape, b.shape, a.dtype, b.dtype)
        if not np.array_equal(a, b):
            bad = a != b
            raise AssertionError((key, int(bad.sum()), np.argwhere(bad)[0], a[bad][0], b[bad][0],
                                  abs(a.astype(float)-b).max()))
    else:
        assert a == b, (key, a, b)


def get_seeds():
    """独立派生训练环境种子。"""
    return [int(x.generate_state(1, dtype=np.uint64)[0]) for x in np.random.SeedSequence(7).spawn(5)]


def external(sim, dags, slot):
    """取五条外生随机流及其可见结果，不比较策略引起的飞行。"""
    return dict(centers=sim.region.centers.copy(), ue=sim.ue.positions.copy(), speeds=sim.ue.speeds.copy(),
                headings=sim.ue.headings.copy(), initial=sim.uav.positions.copy() if slot == 0 else None,
                dags=dags, streams={k: v.bit_generator.state for k, v in vars(sim.streams).items()})


def reference(settings, path):
    """用独立种子直接调用场景、移动与到达生成器，按实际采样顺序留档。"""
    from environment_v2.entities.region import Region
    from environment_v2.entities.uav import UAV
    from environment_v2.entities.user import UE
    from environment_v2.workload.arrival import ArrivalProcess

    seeds = get_seeds()
    assert len(set(seeds)) == 5
    with path.open("wb") as stream:
        for number, length in enumerate([200, 200, 3]):
            envs = []
            for seed in seeds:
                parts = np.random.SeedSequence([seed, number]).spawn(5)
                flows = SimpleNamespace(**dict(zip(("scene","mobility","arrival","dag","deadline"),
                                                   map(np.random.default_rng, parts))))
                region = Region.create(settings.region, flows.scene)
                uav = UAV.create(settings.uav, settings.region, flows.scene)
                ue = UE.create(settings.user, settings.region, region, flows.scene)
                envs.append(SimpleNamespace(region=region, ue=ue, uav=uav, streams=flows,
                                            arrival=ArrivalProcess(settings, region, flows)))
            for t in range(length):
                for i, env in enumerate(envs):
                    dags = env.arrival.generate(t, env.ue.positions)
                    pickle.dump((i, seeds[i], number, t, external(env, dags, t)), stream, protocol=5)
                    env.ue.move(settings.user, settings.region, env.region, env.streams.mobility)
            print("reference", number, length, seeds, stream.tell(), flush=True)


def check_disk(settings, path):
    """用小容量同一实现核对容量、片段端点、版本、隔离和回收。"""
    from experiments_v2.runs import online
    from methods_v2.mappo.replay import DiskReplay

    args = online.build_args(device="cpu", train_seed=7, buffer_capacity=2000)
    pool = DiskReplay(path / "seed7", args, 200)
    other = DiskReplay(path / "seed8", args, 200)
    rng = np.random.default_rng(17)

    seeds = get_seeds()

    def sample(ep, t):
        k = t % 3
        return dict(episode=ep, env_id=ep%5, env_seed=seeds[ep%5], local_episode=ep//5,
                    slot=t, version=t//64, reward=t+.25, done=t==199, value=float(t),
                    state=np.full(317,t,np.float32), next_state=np.full(317,t+1 if t<199 else 0,np.float32),
                    observations=np.zeros((5,59),np.float32), landing=np.zeros((5,2)),
                    flight=np.zeros((5,2),np.float32), command=np.zeros((5,2)),
                    flight_log_probs=np.full((5,1),-.1,np.float32), keys=np.array([[9,j] for j in range(k)],dtype=int).reshape(-1,2),
                    owners=np.arange(k), available_actions=np.ones((k,6),bool),
                    task_features=np.full((k,6,27),t,np.float32), placements=np.full((k,1),t%6),
                    placement_log_probs=np.full((k,1),-.2,np.float32))

    other.append(dict(sample(0,0), reward=88.))
    for ep in range(10):
        for t in range(200):
            pool.append(sample(ep,t))
            if ep == 0 and t == 126:
                assert len(pool.offsets[0])-1 == 127
                with np.testing.assert_raises(ValueError):
                    pool.sample(1,rng,2)
            if ep == 0 and t == 127:
                batch, stats = pool.sample(1,rng,2)
                assert stats["segments"] == [(0,0)] and batch["version"].unique().tolist() == [0,1]
                assert not batch["dones"].any() and batch["next_states"][-1,0] == 128
                assert batch["task_counts"].tolist() == [j%3 for j in range(128)]
    assert pool.slot_count == 2000 and not pool.retired_count
    expected = [sample(0,t) for t in range(200)]
    compare(pool.read(0,0,200), expected)
    assert expected[1]["keys"][0].tolist() == expected[2]["keys"][0].tolist()
    assert expected[1]["placements"][0] != expected[2]["placements"][0]
    with (path/"fixture.pkl").open("wb") as out:
        pickle.dump(expected,out,protocol=5)
    starts = set()
    same = False
    while not ({0,72} <= starts and same):
        _, stats = pool.sample(5,rng,3)
        ids, positions = zip(*stats["segments"])
        assert len(set(ids)) == 5
        starts.update(positions)
        same |= len(set(i%5 for i in ids)) < 5
    assert min(starts)==0 and max(starts)==72 and pool.slot_count==2000
    old = pool.directory/"0.bin"
    size, allocated = old.stat().st_size, old.stat().st_blocks*512
    before = pool.bytes
    for ep in range(10,15):
        pool.append(sample(ep,0))
    assert pool.slot_count==1805 and pool.retired_count==200 and not old.exists() and 0 not in pool.offsets
    assert pool.bytes == sum(p.stat().st_size for p in pool.directory.iterdir()) < before
    assert other.read(0,0,1)[0]["reward"] == 88.
    print("FIFO PASS", before, pool.bytes, "retired bytes", size, allocated, "steps", pool.slot_count,
          "starts", sorted(starts), "same env", same, "updates", 0, flush=True)


def progress(env):
    """取可逐值比对的事件进度、各设备队列和累计统计。"""
    rt = env.env.runtime
    return dict(snapshot=env.snapshot, external=external(env.env, env.snapshot.new_dags, env.snapshot.slot),
                cpu={k:(s.running,[task.key for task in s.queued]) for k,s in rt.servers.items()},
                channels={k:(s.active,list(s.queued)) for k,s in rt.channels.items()},
                waiting=rt._waiting_routes, events=rt._events, metrics=vars(env.metrics))


def check_rebuild(settings, path):
    """用同一局真实动作恢复在途任务，逐步比到下一局开头。"""
    import torch
    from experiments_v2.runs import online, worker
    from experiments_v2.checks import slot_runtime

    args = online.build_args(device="cpu",train_seed=7)
    envs = [worker.Environment(settings,args) for _ in range(5)]
    seeds = get_seeds()
    frames = [env.reset(seed,0) for env,seed in zip(envs,seeds)]
    others = [external(x.env,x.snapshot.new_dags,0) for x in envs[1:]]
    envs[0].step((np.zeros((5,2)), [((d,t),None) for d,nodes in envs[0].snapshot.decisions.items() for t in nodes]))
    frame = envs[0].reset(seeds[0],0)
    compare(frame,frames[0])
    compare(others,[external(x.env,x.snapshot.new_dags,0) for x in envs[1:]])
    env = envs[0]
    restored = worker.Environment(settings,args)
    torch.manual_seed(7)
    policy = online.Policy(env.builder,args)
    gen = torch.Generator().manual_seed(int(np.random.SeedSequence([seeds[0],0]).generate_state(1,dtype=np.uint64)[0]))
    actions, seen = [], Counter()
    split = None
    for t in range(200):
        rt = env.env.runtime
        cases = dict(active=len(rt.dag_runtimes), cpu=sum(s.running is not None for s in rt.servers.values()),
                     cpu_queue=sum(len(s.queued) for s in rt.servers.values()), transfers=len(rt._active_transfers),
                     queued=sum(len(s.queued) for s in rt.channels.values()),
                     partial=sum(j.remaining_bits < j.payload_bits for j in rt._active_transfers.values()),
                     returns=sum(k[1]=="return" and bool(v.paths) for k,v in env.snapshot.data.items()))
        if split is None and cases["active"] and (cases["returns"] or t>=20):
            split=t
            compare(frame,restored.reset(seeds[0],0,actions))
            with (path/"rebuild.pkl").open("wb") as f:
                pickle.dump((actions,progress(env),progress(restored)),f,protocol=5)
            print("rebuild", t, cases, flush=True)
        if split is not None:
            seen.update(cases)
            compare(progress(env),progress(restored),str(t))
        action = policy.act(frame["features"],gen)[0]
        actions.append(action)
        result = env.step(action)
        if split is not None:
            other=restored.step(action)
            compare(result["step"],other["step"])
            compare(result["frame"],other["frame"])
        frame=result["frame"]
    assert result["done"] and result["step"]["active_dags"]
    compare(env.reset(seeds[0],1),restored.reset(seeds[0],1))
    compare(progress(env),progress(restored))
    assert all(seen[k] for k in ("active","cpu","cpu_queue","transfers","partial","returns"))
    if not seen["queued"]:
        slot_runtime.check_queues(settings)
    print("rebuild PASS",split,dict(seen),"next slot",env.snapshot.slot,"updates",0,flush=True)


if __name__ == "__main__":
    from environment_v2.settings import load_settings
    settings = load_settings(ROOT/"config")
    out = Path(sys.argv[2])
    if sys.argv[1] == "disk":
        check_disk(settings,out)
    else:
        reference(settings,out/"reference.pkl")
        check_rebuild(settings,out)

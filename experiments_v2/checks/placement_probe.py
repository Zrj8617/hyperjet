"""复用冻结状态比较独立放置调整，并导出同种子轨迹与编码权重诊断。"""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import sys
from pathlib import Path
import importlib.util
import json
import pickle
import time
from collections import Counter
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'output/checks/placement_probe_1201'


def save(name, data):
    """保存本轮检查结果。"""
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def load_module(name, path):
    """读取已有检查实现。"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frozen_probe():
    """固定原动作，分别尝试单任务与整DAG迁移。"""
    diag = load_module('placement_diag', ROOT / 'output/checks/placement_diag_1130/diag.py')
    ctx = diag.context('G0')
    policy, builder = ctx['policy'], ctx['builder']
    results = []
    for episode in range(10):
        with (diag.FLOOR / f'snapshots/G0/episode{episode}.pkl').open('rb') as stream:
            frozen = pickle.load(stream)
        for item in frozen['samples']:
            if item['slot'] not in (50, 150):
                continue
            snapshot, base = item['snapshot'], item['hh']
            evaluator = diag.floor.SlotEvaluator(frozen['settings'], snapshot)
            baseline = evaluator.score(base)
            features = builder.build(snapshot)
            gb = diag.train.GraphBuilder(ctx['settings'], builder.ers, ctx['args'].hypergraph)
            inputs = diag.train.build_graph_inputs(snapshot, features, gb)
            inputs.update(diag.train.build_flight_inputs(snapshot, features, gb))
            observed = []
            hook = policy.placement_actor.register_forward_hook(lambda m, x, y: observed.append(y))
            with torch.no_grad():
                action, _, _ = policy.act(features, None, deterministic=True, graph_inputs=inputs, flight_graphs=inputs['flight_graphs'], flight_nodes=inputs['flight_nodes'])
            assert dict(action[1]) == base
            order = np.concatenate(inputs['slot_task_indices'])
            original = observed[-1].probs.detach().clone()
            probabilities = original.numpy()[np.argsort(order)]
            by_key = dict(zip(features.keys, probabilities))
            encoder = policy.placement_actor.encoder
            weights = encoder.raw_type_weights.detach().clone()
            with torch.no_grad():
                encoder.raw_type_weights.zero_()
                policy.act(features, None, deterministic=True, graph_inputs=inputs, flight_graphs=inputs['flight_graphs'], flight_nodes=inputs['flight_nodes'])
                equal = observed[-1].probs.detach().clone()
                encoder.raw_type_weights.copy_(weights)
            hook.remove()
            single, whole = [], []
            single_gain = {}
            for dag in snapshot.new_dags:
                if dag.id not in snapshot.candidates:
                    continue
                owner = int(snapshot.manager_uav[dag.ue_id])
                for task in range(dag.num_tasks):
                    key = (dag.id, task)
                    for node in snapshot.candidates[dag.id]:
                        if node == base[key]:
                            continue
                        trial = dict(base)
                        trial[key] = node
                        gain = baseline - evaluator.score(trial)
                        single_gain[key, node] = gain
                        single.append(dict(dag=dag.id, task=task, target=node, neighbor=node is not None and node != owner, gain_s=gain, probability=float(by_key[key][0 if node is None else node+1])))
                for node in snapshot.candidates[dag.id]:
                    changed = [(dag.id, t) for t in range(dag.num_tasks) if base[dag.id, t] != node]
                    if not changed:
                        continue
                    trial = dict(base)
                    for key in changed:
                        trial[key] = node
                    gain = baseline - evaluator.score(trial)
                    whole.append(dict(dag=dag.id, target=node, changed=len(changed), neighbor=node is not None and node != owner, gain_s=gain, best_single_gain_s=max(single_gain[key,node] for key in changed)))
            row = dict(episode=episode, slot=item['slot'], dags=len(snapshot.new_dags), baseline_s=baseline, single=single, whole=whole, equal_weight_mean_tv=float((original-equal).abs().sum(-1).mean()/2), equal_weight_action_changes=int((original.argmax(-1)!=equal.argmax(-1)).sum()), tasks=len(features.keys))
            results.append(row)
            save('frozen.json', results)
            print('frozen', episode, item['slot'], flush=True)
    return results


def export_runs():
    """沿真实训练评估入口导出episode0轨迹并检查日志和权重。"""
    from experiments_v2.runs import train
    from environment_v2.settings import load_settings
    from environment_v2.simulator import Simulator
    from methods_v2.mappo.policy import checkpoint_args
    groups = {'MMM':'mlp-mlp-mlp', 'HMM':'hgnn-mlp-mlp', 'MHM':'mlp-hgnn-mlp', 'HHM':'hgnn-hgnn-mlp', 'HHH':'hgnn-hgnn-hgnn'}
    reports = {}
    for label, suffix in groups.items():
        name = f's3-{suffix}-gamma50_1130'
        run = ROOT / 'output/runs' / name
        cp = torch.load(run/'seed10/checkpoints/checkpoint_0400.pt', map_location='cpu', weights_only=False)
        settings = load_settings(run/'config')
        args = checkpoint_args(cp['args'])
        train.initialize_worker(settings,args)
        trajectory, ue_frames, actions = [], {}, []
        original_step, original_reset = Simulator.step, Simulator.reset
        hotspots = {}
        def reset(simulator, seed, episode):
            snapshot = original_reset(simulator, seed, episode)
            hotspots.update(centers=simulator.region.centers.tolist(), radius_m=simulator.region.radius_m)
            return snapshot
        def step(simulator, flight, placements):
            snapshot = simulator.snapshot
            trajectory.append(snapshot.uav_positions[:,:2].copy().tolist())
            if snapshot.slot in (0,199):
                ue_frames[snapshot.slot] = snapshot.ue_positions[:,:2].tolist()
            actions.append(np.asarray(flight).tolist())
            result = original_step(simulator, flight, placements)
            if result[0].done:
                trajectory.append(simulator.uav.positions[:,:2].tolist())
            return result
        Simulator.step, Simulator.reset = step, reset
        try:
            actors = tuple({k:v.numpy() for k,v in cp[name].items()} for name in ('flight_actor','placement_actor'))
            critic = {k:v.numpy() for k,v in cp['critic'].items()}
            result = train.collect_episode((1,0,actors,critic,True))
        finally:
            Simulator.step, Simulator.reset = original_step, original_reset
        metrics = result['metrics'].report()
        rows = []
        for date in (['1127','1130'] if label!='HHH' else ['1130']):
            path = ROOT / 'output/runs' / f's3-{suffix}-gamma50_{date}/seed10/metrics.jsonl'
            for line in path.read_text().splitlines():
                try: row=json.loads(line)
                except json.JSONDecodeError: continue
                if row.get('kind') in ('update','evaluation','evaluation_episode'):
                    rows.append(row)
        reference = next(r for r in reversed(rows) if r.get('kind')=='evaluation_episode' and r.get('update')==400 and r.get('episode')==0)
        differences = {k:metrics[k]-reference[k] for k in metrics if k in reference and isinstance(metrics[k],(float,int))}
        assert max(abs(v) for v in differences.values()) < 1e-10
        weight_history = {}
        for update in (1,100,200,400):
            date = '1127' if label!='HHH' and update<=200 else '1130'
            path=ROOT/'output/runs'/f's3-{suffix}-gamma50_{date}/seed10/checkpoints/checkpoint_{update:04d}.pt'
            saved=torch.load(path,map_location='cpu',weights_only=False)
            weight_history[update]={}
            for actor in ('flight_actor','placement_actor','critic'):
                weight_history[update][actor]={k:(torch.nn.functional.softplus(v)/torch.nn.functional.softplus(v).mean()).tolist() for k,v in saved[actor].items() if k.endswith('raw_type_weights')}
        updates={r['update']:r for r in rows if r['kind']=='update'}
        stages={}
        fields=[k for k in updates[400] if any(s in k for s in ('entropy','log_std','grad_norm','approx_kl','clip_fraction','average_delay','covered_share'))]
        for lo,hi in ((1,20),(181,200),(381,400)):
            stages[f'{lo}-{hi}']={k:np.asarray([updates[u][k] for u in range(lo,hi+1) if k in updates[u]]).mean(axis=0).tolist() for k in fields}
        reports[label]=dict(name=name,checkpoint_update=400,training_seed=10,evaluation_seed=1,episode=0,trajectory=trajectory,ue_frames=ue_frames,hotspots=hotspots,side_length=settings.region.side_length_m,metrics=metrics,replay_differences=differences,weight_history=weight_history,stages=stages,clipped_action_fraction=float((np.abs(actions)>=1).mean()))
        save('runs.json',reports)
        print('trajectory',label,flush=True)


def main():
    """单进程执行已授权的冻结检查和轨迹导出。"""
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started=time.time()
    frozen_probe()
    export_runs()
    save('complete.json',dict(elapsed_s=time.time()-started))


if __name__=='__main__':
    main()

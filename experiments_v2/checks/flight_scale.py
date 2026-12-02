"""配对随机数比较冻结飞行策略的三档采样标准差。"""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import sys
from pathlib import Path
import json
import time
import subprocess
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments_v2.runs import train
from experiments_v2.runs.metrics import summarize
from environment_v2.settings import load_settings
from methods_v2.mappo.policy import Policy, checkpoint_args
from methods_v2.learning.distributions import FixedNormal, FixedCategorical


def save(path, value):
    """写本轮检查的原始记录。"""
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    """单CPU线程完成三档各十回合，不更新参数。"""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out=ROOT/'output/checks/flight_scale_1202'
    out.mkdir(parents=True,exist_ok=True)
    baseline={}
    for key,command in [('branch',['branch','--show-current']),('head',['rev-parse','HEAD']),('status',['status','--porcelain=v1']),('diff_stat',['diff','--stat'])]:
        baseline[key]=subprocess.check_output(['git','-c','core.autocrlf=true',*command],cwd=ROOT,text=True)
    baseline['command']=sys.argv
    if not (out/'baseline.json').exists():
        save(out/'baseline.json',baseline)
    run=ROOT/'output/runs/s3-hgnn-hgnn-mlp-gamma50_1130'
    path=run/'seed10/checkpoints/checkpoint_0400.pt'
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    args=checkpoint_args(checkpoint['args'])
    settings=load_settings(run/'config')
    train.initialize_worker(settings,args)
    policy=train.worker_state[2]
    actor_states=tuple({k:v.numpy() for k,v in checkpoint[n].items()} for n in ('flight_actor','placement_actor'))
    critic={k:v.numpy() for k,v in checkpoint['critic'].items()}
    original_normal=FixedNormal.sample
    original_categorical=FixedCategorical.sample
    original_act=Policy.act
    context={}

    def act(instance,features,*positional,**kwargs):
        """保存当前任务键供跨档配对使用。"""
        context['features']=features
        return original_act(instance,features,*positional,**kwargs)

    def normal(distribution,generator):
        """同一时隙使用相同标准高斯噪声，仅缩放其幅度。"""
        slot=train.worker_state[0].snapshot.slot
        noise=context['noise'][slot]
        value=distribution.mean+distribution.stddev*context['scale']*noise
        context['clip_count']+=int((value.abs()>1).sum())
        context['component_count']+=value.numel()
        context['mean_sum']+=distribution.mean.detach().numpy().sum(axis=0)
        return value

    def categorical(distribution,generator):
        """按时隙、UE、子任务和候选配对Gumbel噪声。"""
        snapshot=train.worker_state[0].snapshot
        dags={dag.id:dag for dag in snapshot.new_dags}
        keys=context['features'].keys
        users=[dags[d].ue_id for d,t in keys]
        tasks=[t for d,t in keys]
        noise=context['gumbel'][snapshot.slot,users,tasks]
        return (distribution.logits+noise).argmax(dim=-1,keepdim=True)

    Policy.act,FixedNormal.sample,FixedCategorical.sample=act,normal,categorical
    rows=json.loads((out/'episodes.json').read_text()) if (out/'episodes.json').exists() else []
    metrics={str(scale):[] for scale in (1.0,.5,.25)}
    for row in rows:
        restored=dict(row)
        restored.update(reward=row['episode_return'],delay_s=row['total_delay_s'],
                        covered_delay_s=row['covered_average_delay_s']*row['covered_offers'],
                        uncovered_delay_s=row['uncovered_average_delay_s']*row['uncovered_offers'],
                        task_ue=round(row['covered_task_ue_share']*row['covered_tasks']),
                        task_manager=round(row['covered_task_manager_share']*row['covered_tasks']),
                        task_neighbor=round(row['covered_task_neighbor_share']*row['covered_tasks']),
                        invalid=row['invalid_placements'],energy={k:v for k,v in row.items() if k.endswith('_energy_j')})
        metrics[str(row['scale'])].append(SimpleNamespace(**restored))
    completed={(r['episode'],r['scale']) for r in rows}
    started=time.time()
    try:
        for episode in range(10):
            rng=np.random.default_rng(np.random.SeedSequence([1,episode,1202]))
            context['noise']=torch.tensor(rng.standard_normal((200,settings.uav.count,2)),dtype=torch.float32)
            uniform=rng.random((200,settings.user.count,settings.dag.max_tasks,settings.uav.count+1))
            context['gumbel']=torch.tensor(-np.log(-np.log(uniform)),dtype=torch.float32)
            for scale in (1.0,.5,.25):
                if (episode,scale) in completed:
                    continue
                context.update(scale=scale,clip_count=0,component_count=0,mean_sum=np.zeros(2))
                result=train.collect_episode((1,episode,actor_states,critic,False))
                report=result['metrics'].report()
                assert report['invalid_placements']==0
                metrics[str(scale)].append(result['metrics'])
                rows.append(dict(scale=scale,episode=episode,**report,clipped_components=context['clip_count'],action_components=context['component_count'],clipped_component_share=context['clip_count']/context['component_count'],elapsed_s=result['elapsed_s']))
                del result
                save(out/'episodes.json',rows)
                print('completed',episode,scale,'delay',report['average_delay_s'],'elapsed',rows[-1]['elapsed_s'],flush=True)
        aggregate={scale:summarize(values) for scale,values in metrics.items()}
        for scale in aggregate:
            selected=[r for r in rows if str(r['scale'])==scale]
            aggregate[scale]['clipped_component_share']=sum(r['clipped_components'] for r in selected)/sum(r['action_components'] for r in selected)
        reference={r['episode']:r for r in rows if r['scale']==1}
        paired={}
        for scale in (.5,.25):
            selected=[r for r in rows if r['scale']==scale]
            assert all(r['offers']==reference[r['episode']]['offers'] for r in selected)
            differences=[r['average_delay_s']-reference[r['episode']]['average_delay_s'] for r in selected]
            paired[str(scale)]=dict(delay_differences_s=differences,wins=int(sum(d<0 for d in differences)),mean_difference_s=float(np.mean(differences)),difference_std_s=float(np.std(differences)))
        summary=dict(source=str(path),training_seed=10,checkpoint_update=400,evaluation_seed=1,episodes=list(range(10)),scales=[1,.5,.25],original_std=np.exp(checkpoint['flight_actor']['flight.log_std'].numpy()).tolist(),aggregate=aggregate,paired=paired,elapsed_s=time.time()-started,randomization='同一episode预生成200时隙高斯噪声；卸载按时隙/UE/子任务/候选共用Gumbel噪声。与原训练共享随机数流实现不同，但保持高斯和Categorical采样分布；三档同口径。',scope='冻结模型的随机执行检查，不是正式确定性评估；网络参数及均值函数不变，轨迹改变会使后续输入与输出均值改变。未训练、未改变gamma/熵系数、未写checkpoint。')
        save(out/'summary.json',summary)
        print('finished',summary['elapsed_s'],flush=True)
    finally:
        Policy.act,FixedNormal.sample,FixedCategorical.sample=original_act,original_normal,original_categorical


if __name__=='__main__':
    main()

"""用真实随机采样拆分飞行log_std的PPO与熵梯度，不更新参数。"""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import sys
from pathlib import Path
import json
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments_v2.runs import train
from environment_v2.settings import load_settings
from methods_v2.mappo.policy import checkpoint_args
from methods_v2.learning.buffer import RolloutBuffer
from methods_v2.learning.valuenorm import ValueNorm
from methods_v2.learning.distributions import FixedNormal


def main():
    """单CPU线程采四回合，保存原数与三项梯度。"""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started=time.time()
    out=ROOT/'output/checks/flight_gradient_1201'
    out.mkdir(parents=True,exist_ok=True)
    run=ROOT/'output/runs/s3-hgnn-hgnn-mlp-gamma50_1130'
    checkpoint=torch.load(run/'seed10/checkpoints/checkpoint_0400.pt',map_location='cpu',weights_only=False)
    args=checkpoint_args(checkpoint['args'])
    settings=load_settings(run/'config')
    train.initialize_worker(settings,args)
    policy=train.worker_state[2]
    actor_states=tuple({k:v.numpy() for k,v in checkpoint[n].items()} for n in ('flight_actor','placement_actor'))
    critic={k:v.numpy() for k,v in checkpoint['critic'].items()}
    normalizer=ValueNorm(1)
    normalizer.load_state_dict(checkpoint['value_normalizer'])
    buffer=RolloutBuffer(args)
    means,actions,old_probs,episode_metrics=[],[],[],[]
    first=checkpoint['next_episode']
    for episode in range(first,first+4):
        observed=[]
        hook=policy.flight_actor.register_forward_hook(lambda m,x,y: observed.append(y.mean.detach().numpy().copy()))
        result=train.collect_episode((10,episode,actor_states,critic,False))
        hook.remove()
        samples=result['samples']
        means.extend(observed)
        actions.extend(s['flight'] for s in samples)
        old_probs.extend(s['flight_log_probs'] for s in samples)
        buffer.add_episode([{} for _ in samples],result['rewards'],result['values'])
        episode_metrics.append(dict(episode=episode,**result['metrics'].report()))
        assert episode_metrics[-1]['invalid_placements']==0
        del result,samples,observed
        print('sampled',episode,flush=True)
    buffer.compute_returns(normalizer)
    raw=buffer.returns-normalizer.denormalize(buffer.value_preds)
    advantage=(raw-raw.mean())/(raw.std()+1e-5)
    mean=torch.tensor(np.asarray(means).reshape(-1,2))
    action=torch.tensor(np.asarray(actions).reshape(-1,2))
    old=torch.tensor(np.asarray(old_probs).reshape(-1,1))
    adv=torch.tensor(np.repeat(advantage,settings.uav.count,axis=0))
    log_std=policy.flight_actor.flight.log_std.detach().clone().requires_grad_(True)
    dist=FixedNormal(mean,log_std.exp(),validate_args=False)
    ratios=(dist.log_probs(action)-old).exp()
    losses=-torch.minimum(ratios*adv,ratios.clamp(1-args.clip_param,1+args.clip_param)*adv)
    entropy_loss=-args.entropy_coef*dist.entropy().mean()
    ppo_grad=torch.autograd.grad(losses.mean(),log_std,retain_graph=True)[0]
    entropy_grad=torch.autograd.grad(entropy_loss,log_std,retain_graph=True)[0]
    combined=torch.autograd.grad(losses.mean()+entropy_loss,log_std,retain_graph=True)[0]
    per_episode=[]
    for i,episode in enumerate(range(first,first+4)):
        g=torch.autograd.grad(losses[i*1000:(i+1)*1000].mean(),log_std,retain_graph=True)[0]
        per_episode.append(dict(episode=episode,ppo_gradient=g.tolist(),entropy_gradient=entropy_grad.tolist(),combined_gradient=(g+entropy_grad).tolist()))
    error=float((combined-ppo_grad-entropy_grad).abs().max())
    assert torch.isfinite(combined).all() and error<1e-6
    summary=dict(source=str(run/'seed10/checkpoints/checkpoint_0400.pt'),training_seed=10,episodes=list(range(first,first+4)),gamma=args.gamma,gae_lambda=args.gae_lambda,entropy_coef=args.entropy_coef,log_std=log_std.detach().tolist(),std=log_std.detach().exp().tolist(),ppo_gradient=ppo_grad.tolist(),entropy_gradient=entropy_grad.tolist(),combined_gradient=combined.tolist(),gradient_sum_error=error,ratio_max_difference_from_one=float((ratios-1).abs().max()),sampled_component_outside_action_range=float((action.abs()>1).float().mean()),per_episode=per_episode,episode_metrics=episode_metrics,elapsed_s=time.time()-started,scope='4个新训练回合共同归一化优势；冻结模型、PPO更新起点；未更新Adam/参数/ValueNorm，不代表32回合15轮历史梯度',sign='损失梯度为负表示梯度下降会增大log_std；实际Adam步还受历史矩影响')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    np.savez_compressed(out/'samples.npz',means=mean.numpy(),actions=action.numpy(),old_log_probs=old.numpy(),advantages=adv.numpy(),returns=buffer.returns,value_preds=buffer.value_preds)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()

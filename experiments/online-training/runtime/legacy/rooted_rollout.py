"""Rooted teacher-forced accepted-path context control, not on-policy token rollout.

Uses existing E6 attention math without changing the simulator. Prefix K/V passed
into later draft steps are detached; gradients through root predictions and own
recursive draft features/K/V are retained. Known HASS context-alignment prior art
makes this a fidelity/baseline control, not a new mechanism.
"""
from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class PairRollout:
    outputs:list
    targets:list
    token_labels:list
    prefix_kv:tuple|None=None


def _validate(features,tokens,roots,horizon):
    if features.ndim!=2 or tokens.ndim!=1 or len(features)!=len(tokens):
        raise ValueError('expected features[L,H],tokens[L]')
    roots=torch.as_tensor(roots,device=features.device,dtype=torch.long)
    if horizon<1 or roots.ndim!=1 or len(roots)==0 or roots.min()<0 or roots.max()+horizon+1>=len(tokens):
        raise ValueError('roots need feature and next-token targets through horizon')
    return roots


def simulator_gradient_functions():
    import e6_sim as sim
    prefix=getattr(sim.prefix,'__wrapped__',None)
    step=getattr(sim.step,'__wrapped__',None)
    if prefix is None or step is None:
        raise RuntimeError('installed E6 no_grad decorators lack __wrapped__; no silent fallback')
    return prefix,step


def rooted_unroll(head,features,tokens,roots,horizon=3,prefix_fn=None,step_fn=None):
    roots=_validate(features,tokens,roots,horizon)
    if prefix_fn is None or step_fn is None:
        prefix_fn,step_fn=simulator_gradient_functions()
    kp,vp,predictions=prefix_fn(head,features[:-1],tokens[1:])
    # Only subsequent incremental steps ignore gradients through cached prefix.
    # Root prediction retains its own original prefix-forward gradient graph.
    kp,vp=kp.detach(),vp.detach()
    hidden=predictions[roots]
    outputs=[hidden];keys=[];values=[]
    for depth in range(2,horizon+1):
        hidden,key,value=step_fn(head,kp,vp,roots,hidden,tokens[roots+depth],roots+depth-1,keys,values)
        keys.append(key);values.append(value);outputs.append(hidden)
    targets=[features[roots+depth].detach() for depth in range(1,horizon+1)]
    labels=[tokens[roots+depth+1] for depth in range(1,horizon+1)]
    return PairRollout(outputs,targets,labels,(kp,vp))


def parallel_unroll_pairs(head,features,tokens,roots,horizon=3):
    from rollout import unroll
    roots=_validate(features,tokens,roots,horizon)
    batch=dict(feats={'final':features[:-1][None]},nxt=tokens[1:][None])
    all_outputs=unroll(head,batch,horizon,noise=False)
    return PairRollout([out[0,roots+depth] for depth,out in enumerate(all_outputs)],
                       [features[roots+depth].detach() for depth in range(1,horizon+1)],
                       [tokens[roots+depth+1] for depth in range(1,horizon+1)])


def pair_loss(rollout,teacher_lm,teacher_probabilities=None):
    teacher_lm=teacher_lm.detach()
    loss=0.;parts=[]
    for depth,(prediction,target) in enumerate(zip(rollout.outputs,rollout.targets)):
        feature=F.smooth_l1_loss(prediction.float(),target.float())
        with torch.no_grad():
            probability=F.linear(target.to(teacher_lm.dtype),teacher_lm).float().softmax(-1) if teacher_probabilities is None else teacher_probabilities[depth].detach()
        soft_ce=-(probability*F.linear(prediction.to(teacher_lm.dtype),teacher_lm).float().log_softmax(-1)).sum(-1).mean()
        loss=loss+feature+.1*soft_ce
        parts.append(dict(feature=float(feature.detach()),soft_ce=float(soft_ce.detach())))
    if not torch.isfinite(loss):raise FloatingPointError('nonfinite rooted/pair loss')
    return loss,parts

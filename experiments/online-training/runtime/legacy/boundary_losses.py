"""Conventional greedy-decision surrogates, NOT exact acceptance objectives."""
import torch
import torch.nn.functional as F

RECIPES=('soft','hard','hinge1','hinge0')


@torch.no_grad()
def teacher_targets(logits,soft=True):
    logits=logits.detach().float()
    return dict(labels=logits.argmax(-1),probabilities=logits.softmax(-1) if soft else None)


def token_terms(logits,targets,recipe):
    if recipe not in RECIPES:raise ValueError('unknown recipe')
    logits=logits.float();labels=targets['labels'].detach()
    if logits.ndim!=2 or labels.shape!=logits.shape[:-1] or len(labels)==0:
        raise ValueError('nonempty valid positions required')
    # Exclude the true winner from its competitor set, including at easy winners.
    winner=logits.gather(-1,labels[:,None]).squeeze(-1)
    if recipe.startswith('hinge'):
        other=logits.scatter(-1,labels[:,None],float('-inf')).max(-1).values
    else:
        with torch.no_grad():other=logits.detach().scatter(-1,labels[:,None],float('-inf')).max(-1).values
    gap=other-winner
    if recipe=='soft':
        probability=targets['probabilities']
        if probability is None:raise ValueError('soft recipe requires fullteacher probabilities')
        per_position=-(probability.detach()*logits.log_softmax(-1)).sum(-1)
    elif recipe=='hard':per_position=F.cross_entropy(logits,labels,reduction='none')
    else:per_position=F.relu(gap+(1. if recipe=='hinge1' else 0.))
    with torch.no_grad():
        metrics=dict(greedy_teacher_argmax_agreement=float((logits.argmax(-1)==labels).float().mean()),active_zero_margin_fraction=float((gap>0).float().mean()),active_unit_margin_fraction=float((gap+1>0).float().mean()),exact_tie_fraction=float((gap==0).float().mean()))
    return per_position,metrics


def boundary_loss(outputs,target,lm,mask,targets,recipe):
    if not mask.any():raise ValueError('no valid response positions')
    lm=lm.detach();truth=target[mask].detach().float();loss=outputs[0].sum()*0;parts=[]
    for output in outputs:
        prediction=output[mask];feature=F.smooth_l1_loss(prediction.float(),truth)
        logits=F.linear(prediction.to(lm.dtype),lm).float()
        token,metrics=token_terms(logits,targets,recipe);token=token.mean()  # ALL positions, including zero hinges.
        loss=loss+feature;loss=loss+.1*token
        parts.append(dict(feature=float(feature.detach()),token=float(token.detach()),**metrics))
    if not torch.isfinite(loss):raise FloatingPointError('nonfinite boundary objective')
    return loss,parts

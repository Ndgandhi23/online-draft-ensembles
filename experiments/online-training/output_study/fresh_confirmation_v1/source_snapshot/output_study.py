"""Output-only calibration interface. No experiment launcher until interface audit.

The frozen teacher projection is distinct from trainable DRAFT projection state.
Nothing in this module modifies the teacher/verifier projection in place.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DraftProjection(nn.Module):
    def __init__(self, teacher_weight, mode='bias', rank=4, seed=0):
        super().__init__()
        if mode not in ('bias','lowrank'):
            raise ValueError('mode must be bias or lowrank')
        self.mode=mode
        self.register_buffer('_base_weight',teacher_weight.detach())
        vocab,hidden=teacher_weight.shape
        if mode=='bias':
            self.bias=nn.Parameter(torch.zeros(vocab,device=teacher_weight.device))
            self.register_parameter('A',None);self.register_parameter('B',None)
        else:
            if rank<1:raise ValueError('positive rank required')
            generator=torch.Generator().manual_seed(seed)
            self.A=nn.Parameter((torch.randn(rank,hidden,generator=generator)/math.sqrt(hidden)).to(teacher_weight.device))
            self.B=nn.Parameter(torch.zeros(vocab,rank,device=teacher_weight.device))
            self.register_parameter('bias',None)

    def forward(self, features):
        # Enforce the output-only contract even if caller forgot torch.no_grad.
        features=features.detach().to(self._base_weight.dtype)
        logits=F.linear(features,self._base_weight)
        if self.A is not None:
            logits=logits+F.linear(F.linear(features,self.A),self.B)
        if self.bias is not None:
            logits=logits+self.bias
        return logits

    def from_cached(self, base_logits, features):
        """Train only residual parameters, reusing frozen head/base-LM work."""
        logits=base_logits.detach()
        features=features.detach()
        if self.A is not None:
            logits=logits+F.linear(F.linear(features.to(self.A.dtype),self.A),self.B).float()
        if self.bias is not None:
            logits=logits+self.bias
        return logits

    @torch.no_grad()
    def scoring_projection(self):
        # Separate allocated draft weight; never merge into teacher matrix.
        draft_weight=self._base_weight if self.A is None else self._base_weight+self.B@self.A
        bias=self.bias
        def project(features):
            logits=F.linear(features.detach(),draft_weight)
            return logits if bias is None else logits+bias
        return project


@torch.no_grad()
def teacher_probabilities(target_features, teacher_weight):
    """Full soft teacher targets always use the ORIGINAL teacher/verifier LM."""
    return F.linear(target_features.to(teacher_weight.dtype),teacher_weight).float().softmax(-1)


def calibration_loss(frozen_features, teacher_prob, draft_projection):
    """Sum-depth mean soft CE; features [depth][response,H], target [response,V]."""
    target=teacher_prob.detach()
    return sum(-(target*draft_projection(features).float().log_softmax(-1)).sum(-1).mean() for features in frozen_features)


@torch.no_grad()
def run_chain_projected(head, project, prefix, starts, *, step_fn, depth=6, topk=8):
    """E6 chain algorithm with explicit DRAFT logits callable and no teacher state.

    Cached verifier labels stay outside this function. It feeds each draft top1
    token back into the next feature step, preserving genuine chain recursion.
    """
    if depth<1:raise ValueError('positive depth required')
    kp,vp,all_outputs=prefix
    hidden=all_outputs[starts]
    ids=project(hidden).topk(topk,-1).indices
    outputs=[ids];draft_keys=[];draft_values=[]
    for k in range(2,depth+1):
        hidden,key,value=step_fn(head,kp,vp,starts,hidden,ids[:,0],starts+k-1,draft_keys,draft_values)
        draft_keys.append(key);draft_values.append(value)
        ids=project(hidden).topk(topk,-1).indices
        outputs.append(ids)
    return torch.stack(outputs,1)

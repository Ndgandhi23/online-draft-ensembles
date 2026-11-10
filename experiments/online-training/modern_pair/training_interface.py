"""Restricted LoRA and validity-guarded official EAGLE3 token objective."""
import sys,types,math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from import_official import load_eagle3

PATHS=['fc']+['midlayer.self_attn.'+n+'_proj' for n in ['q','k','v','o']]+['midlayer.mlp.'+n+'_proj' for n in ['gate','up','down']]


def load_training_class(source):
    load_eagle3(source)
    for suffix in ['train','train.models','train.models.draft','train.data']:
        name='angelslim.compressor.speculative.'+suffix
        m=types.ModuleType(name);m.__package__=name;m.__path__=[str(Path(source)/'angelslim/compressor/speculative'/suffix.replace('.','/'))]
        sys.modules[name]=m
    from angelslim.compressor.speculative.train.models.draft.llama_eagle3 import Eagle3LlamaForCausalLM
    return Eagle3LlamaForCausalLM


class AdapterLinear(nn.Module):
    def __init__(self,base,rank=8):
        super().__init__();self.base=base
        self.A=nn.Parameter(torch.randn(rank,base.in_features,device=base.weight.device)/math.sqrt(base.in_features))
        self.B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device))
    def forward(self,x):return self.base(x)+F.linear(F.linear(x,self.A),self.B)


def add_adapters(model,rank=8):
    for p in model.parameters():p.requires_grad_(False)
    layers={}
    for path in PATHS:
        parent=model
        pieces=path.split('.')
        for name in pieces[:-1]:parent=getattr(parent,name)
        layer=AdapterLinear(getattr(parent,pieces[-1]),rank);setattr(parent,pieces[-1],layer);layers[path]=layer
    return layers


def merged_state(model,layers):
    raw=model.state_dict();out={k:v for k,v in raw.items() if not any(k.startswith(p+'.') for p in layers)}
    for path,l in layers.items():
        out[path+'.weight']=l.base.weight+l.B@l.A
        if l.base.bias is not None:out[path+'.bias']=l.base.bias
    return out


def shift_left(t):return torch.cat([t[:,1:],torch.zeros_like(t[:,-1:])],dim=1)


def known_response_mask(length,prompt_length,depth=0,device=None):
    positions=torch.arange(length,device=device)+depth+2
    return ((positions>=prompt_length)&(positions<length))[None,:,None]


def conditional_teacher(logits,t2d):
    # Boolean selection is ascending target-ID order, matching sorted d2t offsets.
    return logits[...,t2d].float().softmax(-1).detach(),t2d[logits.argmax(-1)][...,None]


def token_ttt(model,aux,tokens,teacher_logits,prompt_length,horizon=3):
    hidden=model.combine_hidden_states(aux)
    B,L,_=hidden.shape;positions=torch.arange(L,device=hidden.device)[None]
    attention=model.prepare_decoder_attention_mask(torch.ones(B,L,dtype=torch.bool,device=hidden.device),(B,L),hidden,0)
    ids=shift_left(tokens);targets=shift_left(teacher_logits);mask=known_response_mask(L,prompt_length,device=hidden.device)
    cache=[[],[]];losses=[];counts=[]
    for depth in range(horizon):
        hidden,cache=model.encode_layers(model.embed_input_ids(ids),hidden,cache,attention,positions,True)
        logits=model.compute_logits(hidden)
        with torch.no_grad():prob,membership=conditional_teacher(targets,model.t2d)
        active=membership*mask
        loss=-(active*prob*logits.log_softmax(-1)).sum(-1).mean()
        losses.append(loss);counts.append(int(active.sum()))
        ids=shift_left(ids);targets=shift_left(targets);mask=shift_left(mask)
    total=sum((.8**depth)*loss for depth,loss in enumerate(losses))
    if not torch.isfinite(total):raise FloatingPointError('nonfinite EAGLE3tokenloss')
    return total,dict(losses=[float(x.detach()) for x in losses],active_counts=counts,
                      response_known_counts=[int(known_response_mask(L,prompt_length,d).sum()) for d in range(horizon)])


def align_rope_to_deployed_config(model):
    """Local parameter-free compatibility correction; original source untouched."""
    if model.config.rope_scaling is not None:
        raise ValueError('explicit compatibility review required for scaled RoPE')
    attn=model.midlayer.self_attn;old=attn.rotary_emb
    before=old.base;theta=model.config.rope_theta
    parameter=next(model.parameters())
    attn.rotary_emb=type(old)(attn.head_dim,max_position_embeddings=attn.max_position_embeddings,
                             base=theta).to(device=parameter.device,dtype=parameter.dtype)
    return dict(shipped_training_base=before,deployed_config_base=theta,parameter_free=True)

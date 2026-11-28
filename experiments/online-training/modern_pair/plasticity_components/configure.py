"""Fixed parameter subsets; unchanged official token objective and deployment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from training_interface import add_adapters

SPECS={
 'frozen':dict(mode='frozen',lr=0.),
 'full':dict(mode='full',lr=1e-5),
 'lora':dict(mode='lora',lr=3e-4),
 'body':dict(mode='body',lr=1e-5),
 'output':dict(mode='output',lr=1e-5),
 'hybrid':dict(mode='hybrid',lr=3e-4,output_lr=1e-5),
}


def configure(model,name):
 spec=SPECS[name];layers={}
 for p in model.parameters():p.requires_grad_(False)
 if name=='full':
  for p in model.parameters():p.requires_grad_(True)
 elif name=='body':
  for module in [model.fc,model.midlayer]:
   for p in module.parameters():p.requires_grad_(True)
 elif name in ['lora','hybrid']:layers=add_adapters(model,8)
 if name in ['output','hybrid']:
  for module in [model.norm,model.lm_head]:
   for p in module.parameters():p.requires_grad_(True)
 for p in model.embed_tokens.parameters():p.requires_grad_(False)
 params=[p for p in model.parameters() if p.requires_grad]
 if name=='hybrid':
  head_ids={id(p) for module in [model.norm,model.lm_head] for p in module.parameters()}
  groups=[dict(params=[p for p in params if id(p) not in head_ids],lr=spec['lr']),
          dict(params=[p for p in params if id(p) in head_ids],lr=spec['output_lr'])]
 else:groups=params
 return layers,params,groups


def optimizer_for(params_or_groups,name):
 return torch.optim.AdamW(params_or_groups,lr=SPECS[name]['lr'],betas=(.9,.95),weight_decay=0)

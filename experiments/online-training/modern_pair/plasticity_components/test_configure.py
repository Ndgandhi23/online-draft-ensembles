import unittest
import torch
from torch import nn
from configure import configure,optimizer_for
class Toy(nn.Module):
 def __init__(self):
  super().__init__();self.embed_tokens=nn.Embedding(7,4);self.fc=nn.Linear(4,4)
  self.midlayer=nn.Module();self.midlayer.self_attn=nn.Module();self.midlayer.mlp=nn.Module()
  for n in ['q_proj','k_proj','v_proj','o_proj']:setattr(self.midlayer.self_attn,n,nn.Linear(4,4,bias=False))
  for n in ['gate_proj','up_proj','down_proj']:setattr(self.midlayer.mlp,n,nn.Linear(4,4,bias=False))
  self.midlayer.input_layernorm=nn.LayerNorm(4);self.norm=nn.LayerNorm(4);self.lm_head=nn.Linear(4,7,bias=False)
class Configuration(unittest.TestCase):
 def test_subsets(self):
  for mode in ['full','body','output','lora','hybrid']:
   m=Toy();layers,params,groups=configure(m,mode);names=[n for n,p in m.named_parameters() if p.requires_grad]
   self.assertTrue(params);self.assertFalse(any(n.startswith('embed_tokens.') for n in names))
   if mode=='body':self.assertTrue(all(n.startswith(('fc.','midlayer.')) for n in names))
   if mode=='output':self.assertTrue(all(n.startswith(('norm.','lm_head.')) for n in names))
   if mode=='lora':self.assertTrue(all(n.endswith(('.A','.B')) for n in names))
   opt=optimizer_for(groups,mode)
   self.assertFalse(opt.state)
   if mode=='hybrid':
    self.assertEqual([g['lr'] for g in opt.param_groups],[3e-4,1e-5]);self.assertEqual(len({id(p) for g in groups for p in g['params']}),len(params))
if __name__=='__main__':unittest.main()

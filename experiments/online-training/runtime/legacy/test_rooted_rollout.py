import unittest
import torch
from rooted_rollout import rooted_unroll,parallel_unroll_pairs,pair_loss

class Toy(torch.nn.Module):
 def __init__(self):super().__init__();self.scale=torch.nn.Parameter(torch.tensor(.7))
 def forward(self,tokens,features,noise=False):return self.scale*features[0]+tokens[...,None]*.01

class RootedTests(unittest.TestCase):
 def test_root_sampling_known_labels_response_mask_and_no_duplicates(self):
  from run_rooted_study import select_roots
  for lo,hi,length in [(10,99,101),(2,7,10),(100,305,309)]:
   roots=select_roots(lo,hi,length)
   self.assertEqual(len(roots),len(set(roots)))
   self.assertLessEqual(len(roots),64)
   self.assertTrue(all(lo<=j and j+2<hi and j+4<length for j in roots))

 def test_exact_shift_teacher_tokens_and_detached_prefix_gradient(self):
  head=Toy();features=torch.arange(20.).reshape(10,2);tokens=torch.arange(10);roots=torch.tensor([1,3]);seen=[]
  cache=torch.tensor(2.,requires_grad=True)
  def prefix(h,f,t):return cache,cache,h(t[None],[f[None]])[0]
  def step(h,kp,vp,j,hidden,tk,pos,keys,values):
   self.assertFalse(kp.requires_grad);self.assertFalse(vp.requires_grad);seen.append((tk.clone(),pos.clone()))
   out=h.scale*hidden+tk[:,None]*.01+kp*.001
   return out,out*.1,out*.2
  result=rooted_unroll(head,features,tokens,roots,3,prefix,step)
  for depth in range(1,4):
   torch.testing.assert_close(result.targets[depth-1],features[roots+depth]);torch.testing.assert_close(result.token_labels[depth-1],tokens[roots+depth+1])
  torch.testing.assert_close(seen[0][0],tokens[roots+2]);torch.testing.assert_close(seen[1][0],tokens[roots+3])
  torch.testing.assert_close(seen[0][1],roots+1);torch.testing.assert_close(seen[1][1],roots+2)
  result.outputs[0].retain_grad();result.outputs[1].retain_grad();result.outputs[-1].square().mean().backward()
  self.assertGreater(float(result.outputs[0].grad.norm()),0);self.assertGreater(float(result.outputs[1].grad.norm()),0);self.assertIsNone(cache.grad)
 def test_same_pairs_parallel_and_loss_direct(self):
  head=Toy();features=torch.randn(10,2);tokens=torch.arange(10);roots=torch.tensor([1,3])
  result=parallel_unroll_pairs(head,features,tokens,roots,3)
  from rollout import unroll
  original=unroll(head,{'feats':{'final':features[:-1][None]},'nxt':tokens[1:][None]},3,False)
  for k in range(3):torch.testing.assert_close(result.outputs[k],original[k][0,roots+k])
  lm=torch.randn(5,2);loss,_=pair_loss(result,lm)
  direct=sum(torch.nn.functional.smooth_l1_loss(p,t)+.1*(-(t@lm.T).softmax(-1)*(p@lm.T).log_softmax(-1)).sum(-1).mean() for p,t in zip(result.outputs,result.targets))
  torch.testing.assert_close(loss,direct)
 def test_reject_target_boundaries(self):
  with self.assertRaises(ValueError):rooted_unroll(Toy(),torch.randn(5,2),torch.arange(5),[2],3)

if __name__=='__main__':unittest.main()

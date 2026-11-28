import unittest
import torch
from output_study import DraftProjection,teacher_probabilities,calibration_loss,run_chain_projected

class OutputInterfaceTests(unittest.TestCase):
 def test_zero_adapters_exactly_preserve_draft_and_teacher(self):
  torch.manual_seed(0);weight=torch.randn(11,5);features=torch.randn(4,5);original=weight.clone()
  for mode in ('bias','lowrank'):
   projection=DraftProjection(weight,mode)
   torch.testing.assert_close(projection(features),features@weight.T,rtol=0,atol=0)
   torch.testing.assert_close(projection.scoring_projection()(features),features@weight.T,rtol=0,atol=0)
   torch.testing.assert_close(weight,original,rtol=0,atol=0)
 def test_updates_cannot_change_teacher_targets_or_backpropagate_head(self):
  torch.manual_seed(1);weight=torch.randn(7,4);target=torch.randn(3,4);features=torch.randn(3,4,requires_grad=True);original=weight.clone();prob=teacher_probabilities(target,weight)
  for mode in ('bias','lowrank'):
   projection=DraftProjection(weight,mode);optimizer=torch.optim.AdamW(projection.parameters(),lr=.1)
   before=projection(features).detach().clone();loss=calibration_loss([features],prob,projection);loss.backward();optimizer.step()
   self.assertIsNone(features.grad);self.assertFalse(torch.equal(projection(features),before))
   torch.testing.assert_close(weight,original,rtol=0,atol=0);torch.testing.assert_close(teacher_probabilities(target,weight),prob,rtol=0,atol=0)
   torch.testing.assert_close(projection(features),projection.scoring_projection()(features),rtol=1e-5,atol=1e-6)
 def test_cached_base_logits_reproduce_projection_loss_and_gradient(self):
  torch.manual_seed(7);w=torch.randn(9,4);h=torch.randn(5,4);base=h@w.T
  for mode in ('bias','lowrank'):
   p=DraftProjection(w,mode);a=p(h).square().mean();b=p.from_cached(base,h).square().mean()
   torch.testing.assert_close(a,b)
   for x,y in zip(torch.autograd.grad(a,tuple(p.parameters()),retain_graph=True),torch.autograd.grad(b,tuple(p.parameters()))):
    torch.testing.assert_close(x,y)
 def test_chain_uses_corrected_draft_tokens_without_teacher_state(self):
  fed=[]
  def step(head,kp,vp,starts,hidden,tokens,positions,keys,values):
   fed.append(tokens.clone());return hidden,torch.zeros(1),torch.zeros(1)
  starts=torch.tensor([0]);prefix=(None,None,torch.tensor([[1.,0.]]))
  base=lambda h:torch.tensor([[3.,2.,1.]])
  corrected=lambda h:torch.tensor([[0.,2.,4.]])
  a=run_chain_projected(None,base,prefix,starts,step_fn=step,depth=3,topk=2)
  b=run_chain_projected(None,corrected,prefix,starts,step_fn=step,depth=3,topk=2)
  self.assertEqual(a[0,:,0].tolist(),[0,0,0]);self.assertEqual(b[0,:,0].tolist(),[2,2,2])
  self.assertEqual([int(x) for x in fed],[0,0,2,2])

if __name__=='__main__':unittest.main()

import unittest
import torch
from loss_study import recipe_coefficients,recipe_loss
from rollout import objective

class LossStudyTests(unittest.TestCase):
 def test_coefficient_sum(self):
  for recipe in ('feature','token','mix0.03','mix0.1','mix0.3','mix1.0'):
   self.assertAlmostEqual(sum(recipe_coefficients(recipe)),1.1)
 def test_baseline_matches_existing_objective_and_gradients(self):
  torch.manual_seed(0);outs=[torch.randn(2,4,3,requires_grad=True) for _ in range(3)];target=torch.randn(2,4,3);lm=torch.randn(7,3);mask=torch.tensor([[1,1,0,0],[0,1,1,0]],dtype=torch.bool)
  a,_=recipe_loss(outs,target,lm,mask,'mix0.1');b,_=objective(outs,target,lm,mask)
  torch.testing.assert_close(a,b)
  for x,y in zip(torch.autograd.grad(a,outs,retain_graph=True),torch.autograd.grad(b,outs)):
   torch.testing.assert_close(x,y)
 def test_feature_only_omits_projection_token_targets_detached(self):
  pred=torch.randn(1,3,4,requires_grad=True);target=torch.randn(1,3,4,requires_grad=True);mask=torch.ones(1,3,dtype=torch.bool)
  loss,parts=recipe_loss([pred],target,None,mask,'feature');self.assertIsNone(parts['soft_ce_by_depth']);loss.backward();self.assertIsNotNone(pred.grad)
  target.grad=None;pred.grad=None;lm=torch.randn(6,4);prob=torch.randn(3,6).softmax(-1).requires_grad_()
  loss,parts=recipe_loss([pred],target,lm,mask,'token',prob);loss.backward();self.assertIsNone(prob.grad);self.assertIsNone(target.grad);self.assertIsNone(parts['feature_by_depth'])

if __name__=='__main__':unittest.main()

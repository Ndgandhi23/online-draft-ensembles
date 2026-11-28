import unittest
import torch
from boundary_losses import teacher_targets,token_terms,boundary_loss
from loss_study import recipe_loss

class BoundaryTests(unittest.TestCase):
 def targets(self,label):return {'labels':torch.tensor([label]),'probabilities':None}
 def test_true_winner_excluded_and_easy_winner_zero(self):
  logits=torch.tensor([[5.,2.,0.]],requires_grad=True)
  loss,_=token_terms(logits,self.targets(0),'hinge1');self.assertEqual(float(loss.detach()),0.)
  loss.sum().backward();torch.testing.assert_close(logits.grad,torch.zeros_like(logits))
  logits=torch.tensor([[0.,2.,1.]],requires_grad=True);loss,_=token_terms(logits,self.targets(0),'hinge1')
  self.assertEqual(float(loss.detach()),3.);loss.sum().backward();torch.testing.assert_close(logits.grad,torch.tensor([[-1.,1.,0.]]))
 def test_ties_and_zero_hinge_subgradient(self):
  logits=torch.tensor([[2.,2.,0.]],requires_grad=True);loss,metrics=token_terms(logits,self.targets(1),'hinge0')
  self.assertEqual(float(loss.detach()),0.);self.assertEqual(metrics['greedy_teacher_argmax_agreement'],0.)
  loss.sum().backward();torch.testing.assert_close(logits.grad,torch.zeros_like(logits))
  logits.grad=None;loss,_=token_terms(logits,self.targets(1),'hinge1');self.assertEqual(float(loss.detach()),1.)
  loss.sum().backward();torch.testing.assert_close(logits.grad,torch.tensor([[1.,-1.,0.]]))
 def test_mean_includes_easy_zeros_and_teacher_argmax_detached(self):
  logits=torch.tensor([[5.,0.],[0.,2.]],requires_grad=True);targets={'labels':torch.tensor([0,0]),'probabilities':None}
  loss,_=token_terms(logits,targets,'hinge0');self.assertEqual(float(loss.detach().mean()),1.)
  teacher=torch.tensor([[0.,3.,1.]],requires_grad=True);targets=teacher_targets(teacher)
  self.assertEqual(targets['labels'].tolist(),[1]);self.assertFalse(targets['probabilities'].requires_grad)
 def test_hard_ce_gradient_and_frozen_teacher_argmax(self):
  teacher=torch.tensor([[1.,0.,3.]],requires_grad=True);targets=teacher_targets(teacher,soft=False)
  logits=torch.tensor([[0.,2.,1.]],requires_grad=True);loss,_=token_terms(logits,targets,'hard');loss.mean().backward()
  expected=logits.detach().softmax(-1)-torch.tensor([[0.,0.,1.]])
  torch.testing.assert_close(logits.grad,expected);self.assertIsNone(teacher.grad)
 def test_soft_control_exact_loss_gradients_and_empty_rejected(self):
  torch.manual_seed(0);outputs=[torch.randn(1,4,3,requires_grad=True) for _ in range(3)];target=torch.randn(1,4,3);lm=torch.randn(7,3);mask=torch.tensor([[1,0,1,0]],dtype=torch.bool)
  targets=teacher_targets(target[mask]@lm.T)
  a,_=boundary_loss(outputs,target,lm,mask,targets,'soft');b,_=recipe_loss(outputs,target,lm,mask,'mix0.1',targets['probabilities'])
  torch.testing.assert_close(a,b,rtol=0,atol=0)
  for x,y in zip(torch.autograd.grad(a,outputs,retain_graph=True),torch.autograd.grad(b,outputs)):torch.testing.assert_close(x,y,rtol=0,atol=0)
  with self.assertRaises(ValueError):boundary_loss(outputs,target,lm,torch.zeros_like(mask),targets,'hinge0')
  with self.assertRaises(ValueError):token_terms(torch.empty(0,3),{'labels':torch.empty(0,dtype=torch.long)},'hard')

if __name__=='__main__':unittest.main()

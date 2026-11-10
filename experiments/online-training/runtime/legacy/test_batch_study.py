import unittest
import torch
from batch_study import accumulation_window,stream_items

class BatchStudyTests(unittest.TestCase):
 def test_windows_delays_and_partial_flush(self):
  self.assertEqual(accumulation_window(0,10,4),(0,4,4))
  self.assertEqual(accumulation_window(7,10,4),(4,8,4))
  self.assertEqual(accumulation_window(9,10,4),(8,10,2))
  for b in (1,4,12):
   windows=[accumulation_window(t,60,b) for t in range(60)]
   self.assertEqual(sum(t+1==end for t,(_,end,_) in enumerate(windows)),60//b)
   self.assertTrue(all(start<=t<end and end-1-t>=0 for t,(start,end,_) in enumerate(windows)))
 def test_accumulated_mean_equals_batch_gradient_without_early_model_change(self):
  p=torch.nn.Parameter(torch.tensor([1.,2.]));before=p.detach().clone()
  data=[torch.tensor([2.,3.]),torch.tensor([1.,-1.]),torch.tensor([0.,4.])]
  for x in data:
   (p.dot(x).square()/len(data)).backward()
   torch.testing.assert_close(p,before)
  accumulated=p.grad.clone();p.grad=None
  torch.stack([p.dot(x).square() for x in data]).mean().backward()
  torch.testing.assert_close(accumulated,p.grad)
 def test_batch_one_is_current_request_baseline(self):
  p=torch.nn.Parameter(torch.tensor([.7]))
  baseline=(p-2).square().mean()
  _,_,normalizer=accumulation_window(0,60,1)
  scaled=baseline/normalizer
  torch.testing.assert_close(scaled,baseline)
  g1=torch.autograd.grad(baseline,p,retain_graph=True)[0]
  g2=torch.autograd.grad(scaled,p)[0]
  torch.testing.assert_close(g1,g2)
 def test_sql_stream_has_unique_requests_and_return(self):
  pools={'math':[('math',i) for i in range(40)],'sql':[('sql',i) for i in range(40)]}
  items=stream_items('return',60,pools)
  self.assertEqual([i[0] for i in items],['math']*20+['sql']*20+['math']*20)
  self.assertEqual(len(set(items)),60)

if __name__=='__main__':unittest.main()

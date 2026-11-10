import unittest
import numpy as np
from prepare_output_confirmation import collect_ids,assign_disjoint
from analyze_output_confirmation import paired_block_bootstrap

class ConfirmationTests(unittest.TestCase):
 def test_collector_and_disjoint_plans(self):
  self.assertEqual(collect_ids({'x':[['train',1],['test',2],['train','3']]},{'train'}),{('train',1)})
  pools={'math':list(range(9)),'sql':list(range(10,19)),'code':list(range(20,29))}
  assigned=assign_disjoint(pools,seeds=(17,41,83),counts=dict(math=3,sql=3,code=3))
  for domain in pools:
   groups=[set(d[domain]) for d in assigned.values()]
   self.assertEqual(len(set.union(*groups)),9)
   self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
  with self.assertRaises(ValueError):assign_disjoint({'math':[0]},counts={'math':1})
 def test_constant_paired_bootstrap_and_shared_stream_dependence(self):
  q=np.full((3,2,120),-.01);out=np.full_like(q,.7);head=np.ones_like(q)
  result=paired_block_bootstrap(q,out,head,resamples=100)
  np.testing.assert_allclose(result['quality_ci95'],[-.01,-.01]);np.testing.assert_allclose(result['cost_ratio_ci95'],[.7,.7])
  # Opposite shared-block stream effects cancel in EVERY resample iff draws shared.
  varying=np.arange(120).reshape(1,1,120)*.001
  q=np.broadcast_to(np.concatenate((varying,-varying),axis=1),(3,2,120)).copy()
  result=paired_block_bootstrap(q,out,head,resamples=100)
  np.testing.assert_allclose(result['quality_ci95'],[0.,0.],atol=1e-15)

if __name__=='__main__':unittest.main()

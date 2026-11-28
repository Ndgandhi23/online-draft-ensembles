import unittest
from normalized_analysis import pearson,ranks,lag_pairs


class LagAnalysisTests(unittest.TestCase):
    def test_ties_and_zero_variance(self):
        self.assertEqual(ranks([3,1,1]),[2,.5,.5])
        self.assertEqual(pearson([1,2,3],[3,2,1]),-1)
        self.assertIsNone(pearson([1,1],[2,3]))

    def test_fixed_next_request_alignment(self):
        def arm(drift,tau):return {'rows':[dict(item=['x',i],preupdate=dict(starts=[0],tau_chain=t),current_output_kl_before_to_after_final_depth=d) for i,(d,t) in enumerate(zip(drift,tau))]}
        p=lag_pairs(arm([.1,.2,.3,.4],[1,2,4,8]),arm([0]*4,[1]*4),segment=2)
        self.assertEqual(p[0]['output_drift_difference'],.1)
        self.assertEqual(p[0]['next_preupdate_tau_difference'],1)
        self.assertEqual(p[1]['next_preupdate_tau_difference'],3)
        self.assertEqual([x['crosses_boundary'] for x in p],[False,True,False])


if __name__=='__main__':unittest.main()

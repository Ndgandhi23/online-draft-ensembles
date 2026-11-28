import unittest
from feedback_selector import Feedback,FeedbackSelector,unique_tensor_storage_bytes,VerificationCounter


class FeedbackSelectionTests(unittest.TestCase):
    def test_hard_uses_actual_calls_cap_eos_and_earliest_exact_tie(self):
        s=FeedbackSelector('hard')
        feedback=[Feedback(0,'cap',64,32),Feedback(1,'eos',10,5),Feedback(2,'easy',64,16),Feedback(3,'short',27,10)]
        selected=None
        for f in feedback:selected=s.observe(f)
        self.assertEqual(selected.request,0) # exact score2 tie; first wins, despite different EOS length
        self.assertEqual(selected.score,2)
        s.commit_update(selected);self.assertEqual(s.pending,[]);self.assertEqual(s.updates,1)

    def test_sparse_update_only_after_four_completed_requests(self):
        for policy in ['latest','hard']:
            s=FeedbackSelector(policy)
            with self.assertRaises(ValueError):s.observe(Feedback(0,'pending',64,20,False))
            for i in range(3):self.assertIsNone(s.observe(Feedback(i,str(i),64,20+i)))
            selected=s.observe(Feedback(3,'3',64,23));self.assertEqual(selected.request,3)
            with self.assertRaises(ValueError):s.observe(Feedback(4,'4',64,24))
            s.commit_update(selected);self.assertIsNone(s.observe(Feedback(4,'4',64,24)))

    def test_every1_and_invalid_feedback(self):
        s=FeedbackSelector('every1')
        for i in range(8):
            f=Feedback(i,str(i),1,1);self.assertEqual(s.observe(f),f);s.commit_update(f)
        self.assertEqual(s.updates,8)
        with self.assertRaises(ValueError):Feedback(0,'x',0,1).score
        with self.assertRaises(ValueError):Feedback(0,'x',64,0).score

    def test_backing_storage_not_double_counted_for_teacher_views(self):
        import torch
        hidden=torch.zeros(1,5,3)
        batch=dict(feats={'final':hidden[:,:-1]},tgt=hidden[:,1:],nxt=torch.zeros(1,4,dtype=torch.long),mask=torch.ones(1,4,dtype=torch.bool))
        self.assertEqual(unique_tensor_storage_bytes(batch),5*3*4+4*8+4)

    def test_verification_counter_reads_flags_and_restores_hook(self):
        import torch
        class Fake(torch.nn.Module):
            def forward(self,x,init=True):return x+1
        model=Fake()
        with VerificationCounter(model) as counter:
            model(torch.zeros(1));model(torch.zeros(1),init=False);model(torch.zeros(1),init=False)
        self.assertEqual(counter.calls,2)
        self.assertEqual(len(model._forward_pre_hooks),0)
        with self.assertRaises(RuntimeError):
            with VerificationCounter(model):raise RuntimeError('test cleanup')
        self.assertEqual(len(model._forward_pre_hooks),0)


if __name__=='__main__':unittest.main()

import unittest
import torch
from optimizer_study import make_stream,schedule_multiplier,fresh_optimizer


class OptimizerStudyTests(unittest.TestCase):
    def test_unique_domain_return(self):
        pools={'math':list(range(20)),'code':list(range(100,120))}
        stream=make_stream('return',30,pools)
        self.assertEqual(stream,list(range(10))+list(range(100,110))+list(range(10,20)))
        self.assertEqual(len(set(stream)),30)

    def test_local_warmup_same_for_persistent_and_reset(self):
        self.assertEqual([schedule_multiplier(i,2,True) for i in range(2)],[.5,1.])
        self.assertEqual([schedule_multiplier(i,2,False) for i in range(2)],[1.,1.])

    def test_reset_discards_moments_preserves_parameters(self):
        p=torch.nn.Parameter(torch.tensor([1.]))
        opt=fresh_optimizer([p],.01)
        for _ in range(2):
            opt.zero_grad();(p.square().sum()).backward();opt.step()
        self.assertEqual(int(opt.state[p]['step']),2)
        before=p.detach().clone()
        reset=fresh_optimizer([p],.01)
        self.assertEqual(len(reset.state),0)
        torch.testing.assert_close(p,before)
        reset.zero_grad();p.square().sum().backward();reset.step()
        self.assertEqual(int(reset.state[p]['step']),1)
        self.assertEqual(int(opt.state[p]['step']),2)


if __name__=='__main__': unittest.main()

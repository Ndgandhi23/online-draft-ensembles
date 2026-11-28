import unittest
from replay_study import SequenceMemory,pad_batch


class SequenceTests(unittest.TestCase):
    def test_causality_and_capacities(self):
        m=SequenceMemory(3,2,3)
        self.assertIsNone(m.sample(0))
        for i in range(20):
            m.ingest(('x',i),i)
            for scale in [None,1,8]:
                r=m.sample(i,scale)
                self.assertTrue(r is None or r[1]<i)
            self.assertLessEqual(len(m.recent),2)
            self.assertLessEqual(len(m.reservoir),3)
        with self.assertRaises(ValueError):m.ingest(('x',1),1)

    def test_seed_reproducibility(self):
        a,b=SequenceMemory(8),SequenceMemory(8)
        for i in range(12):
            a.ingest(('x',i),i);b.ingest(('x',i),i)
            self.assertEqual(a.sample(i,2),b.sample(i,2))

    def test_right_pad_preserves_loss_and_gradients(self):
        import torch
        from rollout import unroll,objective
        class Causal(torch.nn.Module):
            def __init__(self):
                super().__init__();self.weight=torch.nn.Parameter(torch.randn(3,3))
            def forward(self,nxt,feats,noise=False):
                return (feats[0]@self.weight).cumsum(1)
        torch.manual_seed(7)
        model=Causal()
        bt=dict(feats={'final':torch.randn(1,5,3)},tgt=torch.randn(1,5,3),
                nxt=torch.ones(1,5,dtype=torch.long),mask=torch.tensor([[False,True,True,True,False]]))
        lm=torch.randn(7,3)
        out=unroll(model,bt,3)
        loss,_=objective(out,bt['tgt'],lm,bt['mask'])
        loss.backward();grad=model.weight.grad.clone();model.zero_grad()
        padded=pad_batch(bt,9)
        pout=unroll(model,padded,3)
        ploss,_=objective(pout,padded['tgt'],lm,padded['mask'],valid=padded['valid'])
        ploss.backward()
        self.assertTrue(all(torch.allclose(x,y[:,:5]) for x,y in zip(out,pout)))
        self.assertTrue(torch.allclose(loss,ploss))
        self.assertTrue(torch.allclose(grad,model.weight.grad,rtol=1e-6,atol=1e-6))
        self.assertEqual(int(padded['valid'].sum()),5)
        self.assertEqual(int(padded['mask'].sum()),3)
        with self.assertRaises(ValueError):pad_batch(bt,4)


if __name__=='__main__':unittest.main()

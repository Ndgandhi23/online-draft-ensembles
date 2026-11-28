import unittest
import torch
from rollout import objective, reach_weights, unroll, estimated_flops


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.7))

    def forward(self, tokens, features, noise=False):
        return self.scale * features[0] + tokens[..., None] * 0.01


class RolloutTests(unittest.TestCase):
    def test_alignment_and_recursive_gradient(self):
        model = Toy()
        features = torch.arange(8.).reshape(1, 4, 2)
        batch = {'feats': {'final': features}, 'nxt': torch.ones(1, 4)}
        out = unroll(model, batch, 4)
        expected = model(batch['nxt'], [torch.cat((features[:, :1], out[0][:, :-1]), 1)])
        torch.testing.assert_close(out[1], expected)
        out[-1].sum().backward()
        full_gradient = model.scale.grad.clone()
        model.zero_grad()
        detached = model(batch['nxt'], [torch.cat((features[:, :1], out[-2][:, :-1].detach()), 1)])
        detached.sum().backward()
        self.assertNotAlmostEqual(float(full_gradient), float(model.scale.grad))

    def test_reach_predecessors_and_detachment(self):
        p = torch.tensor([[[.2,.3,.4,.5]], [[.6,.7,.8,.9]], [[.1,.1,.1,.1]]], requires_grad=True)
        weights = reach_weights(p, torch.ones(1,4,dtype=torch.bool), mixture=0, floor=0)
        torch.testing.assert_close(weights[1], torch.tensor([[1.,.2,.3,.4]]))
        torch.testing.assert_close(weights[2], torch.tensor([[1.,.6,.14,.24]]))
        self.assertFalse(weights.requires_grad)
        bounded = reach_weights(p, torch.ones(1,4,dtype=torch.bool))
        self.assertTrue(((bounded >= .25) & (bounded <= 1)).all())

    def test_uniform_equivalence_and_padding(self):
        torch.manual_seed(1)
        predictions = [torch.randn(2,3,4,requires_grad=True) for _ in range(2)]
        target, lm = torch.randn(2,3,4), torch.randn(7,4)
        mask = torch.tensor([[True,True,False],[False,True,False]])
        a, _ = objective(predictions,target,lm,mask)
        b, _ = objective(predictions,target,lm,mask,mode='reach',mixture=1)
        torch.testing.assert_close(a,b)
        for x,y in zip(torch.autograd.grad(a,predictions,retain_graph=True),torch.autograd.grad(b,predictions)):
            torch.testing.assert_close(x,y)
        with self.assertRaises(ValueError):
            objective(predictions,target,lm,mask,valid=torch.zeros_like(mask))

    def test_horizon_one_matches_direct_eagle_loss(self):
        pred, target, lm = torch.randn(1,3,4),torch.randn(1,3,4),torch.randn(7,4)
        mask = torch.ones(1,3,dtype=torch.bool)
        got,_=objective([pred],target,lm,mask,mode='reach')
        direct=torch.nn.functional.smooth_l1_loss(pred,target)+.1*(-(target@lm.T).softmax(-1)*(pred@lm.T).log_softmax(-1)).sum(-1).mean()
        torch.testing.assert_close(got,direct)

    def test_padding_blocks_reach_and_normalized_weights(self):
        valid = torch.tensor([[True, True, False, False]])
        p = torch.full((4, 1, 4), .5)
        weights = reach_weights(p, valid, mixture=0, floor=0)
        self.assertEqual(float(weights[1, 0, 3]), 0.)
        pred = [torch.randn(1,4,3,requires_grad=True) for _ in range(4)]
        loss, info = objective(pred, torch.randn(1,4,3), torch.randn(5,3), valid, valid=valid, mode='reach')
        torch.testing.assert_close(info['weights'][:, valid].mean(-1), torch.ones(4))
        self.assertFalse(info['weights'].requires_grad)
        self.assertTrue(((info['weights'] >= .25) & (info['weights'] <= 4)).all())
        loss.backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() for x in pred))

    def test_flops_increases_with_horizon(self):
        self.assertGreater(estimated_flops(10,20,5,3,4),estimated_flops(10,20,5,3,1))


if __name__ == '__main__':
    unittest.main()

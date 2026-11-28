import unittest
import torch
from training_interface import known_response_mask,conditional_teacher,shift_left


class TrainingInterfaceTests(unittest.TestCase):
    def test_shifted_known_response_boundaries(self):
        mask=known_response_mask(9,4)
        for depth in range(3):
            j=mask[0,:,0].nonzero().flatten()
            self.assertEqual((j+depth+2).tolist(),[4,5,6,7,8])
            self.assertTrue(torch.equal(mask,known_response_mask(9,4,depth)))
            mask=shift_left(mask)

    def test_conditional_mass_and_outside_argmax(self):
        logits=torch.tensor([[[0.,1.,2.,3.,4.,5.],[0.,1.,2.,3.,9.,5.]]])
        support=torch.tensor([True,False,True,False,False,True])
        prob,mask=conditional_teacher(logits,support)
        torch.testing.assert_close(prob.sum(-1),torch.ones(1,2))
        torch.testing.assert_close(prob[0,0],torch.tensor([0.,2.,5.]).softmax(-1))
        self.assertEqual(mask.flatten().tolist(),[True,False])
        self.assertFalse(prob.requires_grad)


if __name__=='__main__':unittest.main()

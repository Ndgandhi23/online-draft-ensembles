import unittest
import torch
from live_online import live_batch


class LiveAlignmentTests(unittest.TestCase):
    def test_first_and_last_response_labels(self):
        ids=torch.arange(9)[None]
        h=torch.arange(18).reshape(1,9,2).float()
        bt=live_batch(ids,h,4)
        j=bt['mask'][0].nonzero().flatten()
        self.assertEqual(j.tolist(),[2,3,4,5,6])
        self.assertEqual(ids[0,j+2].tolist(),[4,5,6,7,8])
        self.assertTrue(torch.equal(bt['nxt'],ids[:,1:]))
        self.assertTrue(torch.equal(bt['feats']['final'],h[:,:-1]))
        self.assertTrue(torch.equal(bt['tgt'],h[:,1:]))
        self.assertEqual(bt['tgt'].dtype,torch.float32)

    def test_incomplete_or_misaligned_rejected(self):
        with self.assertRaises(ValueError):live_batch(torch.ones(1,4,dtype=torch.long),torch.zeros(1,3,2),2)
        with self.assertRaises(ValueError):live_batch(torch.ones(1,4,dtype=torch.long),torch.zeros(1,4,2),4)


if __name__=='__main__':unittest.main()

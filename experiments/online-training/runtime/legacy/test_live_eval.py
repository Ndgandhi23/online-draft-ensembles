import unittest
import torch
from live_eval import useful_tokens


class UsefulOutputTests(unittest.TestCase):
    def test_overshoot_not_counted(self):
        self.assertEqual(useful_tokens(torch.tensor([[9,8,1,3,4,5]]),2,3,2),[1,3,4])

    def test_eos_stops_useful_prefix(self):
        self.assertEqual(useful_tokens(torch.tensor([[9,1,2,7]]),1,3,2),[1,2])


if __name__=='__main__':unittest.main()

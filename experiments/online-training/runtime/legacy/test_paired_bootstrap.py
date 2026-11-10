import unittest
from paired_bootstrap import paired_block_ci


class PairedBootstrapTests(unittest.TestCase):
    def test_constant_effect_and_seed_reproducibility(self):
        args=dict(block_length=3,segments=[4,4],draws=100,rng_seed=7)
        x=paired_block_ci([[.125]*8]*3,**args)
        self.assertEqual(x['mean'],.125);self.assertEqual(x['ci95'],[.125,.125])
        self.assertEqual(x,paired_block_ci([[.125]*8]*3,**args))

    def test_segment_composition_and_alignment(self):
        x=paired_block_ci([[1]*4+[-1]*4],segments=[4,4],draws=100)
        self.assertEqual(x['ci95'],[0,0])
        with self.assertRaises(ValueError):paired_block_ci([[1],[1,2]])


if __name__=='__main__':unittest.main()

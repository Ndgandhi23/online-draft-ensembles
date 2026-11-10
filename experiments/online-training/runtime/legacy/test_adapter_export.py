import unittest
import torch
from adapter_export import LINEARS, export_state


class ExportTests(unittest.TestCase):
    def setup_states(self):
        public={dest+'.weight':torch.zeros(3,4) for dest in LINEARS.values()}
        public.update({'fc.bias':torch.zeros(3),'layers.0.post_attention_layernorm.weight':torch.zeros(3),'embed_tokens.weight':torch.ones(5,3)})
        checkpoint={n+'.weight':torch.ones(3,4) for n in LINEARS}
        checkpoint.update({'fc.bias':torch.ones(3),'norm_w':torch.ones(3)})
        return public,checkpoint

    def test_explicit_mapping_and_merge(self):
        public,ck=self.setup_states()
        lora={n+'.'+ab:torch.ones((2,4) if ab=='A' else (3,2)) for n in LINEARS for ab in 'AB'}
        out=export_state(public,ck,lora,scale=.5)
        for dest in LINEARS.values(): self.assertTrue(torch.equal(out[dest+'.weight'],torch.full((3,4),2.)))
        self.assertTrue(torch.equal(public['fc.weight'],torch.zeros(3,4)))
        self.assertTrue(torch.equal(out['embed_tokens.weight'],public['embed_tokens.weight']))

    def test_refuse_incomplete_and_wrong_shapes(self):
        public,ck=self.setup_states(); del ck['norm_w']
        with self.assertRaises(ValueError):export_state(public,ck)
        public,ck=self.setup_states();ck['q.weight']=torch.zeros(4,4)
        with self.assertRaises(ValueError):export_state(public,ck)


if __name__=='__main__':unittest.main()

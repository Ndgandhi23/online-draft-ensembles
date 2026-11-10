import unittest
from pathlib import Path
from trace_eagle import TraceRecorder,instrument_source


class TraceTests(unittest.TestCase):
    def test_capture_uses_only_verified_nodes_including_root(self):
        import torch
        r=TraceRecorder();r.prefill(torch.tensor([[10,11]]),torch.tensor([[[1.,2.],[3.,4.]]]))
        candidates=torch.tensor([[12,13,14],[12,99,0]])
        hidden=torch.arange(12,dtype=torch.float32).reshape(1,6,2)
        retrieve=torch.tensor([[0,2,5],[0,1,-1]])
        r.verified(candidates,0,0,retrieve,hidden,2,0) # no accepted draft extension; root still verified
        trace=r.finish(torch.tensor([[10,11,12]]),torch.tensor([[13]]),'token_cap')
        self.assertEqual(trace.hidden[0,-1].tolist(),[0.,1.])
        self.assertEqual(trace.cycles[0]['accepted_draft_tokens'],0)
        self.assertEqual(trace.provenance[-1]['tree_node'],0)
        self.assertEqual(trace.pending_correction.item(),13)
        self.assertEqual(trace.tokens.tolist(),[[10,11,12]]) # pending correction is not invented output
        bt=trace.training_batch(2);self.assertEqual(int(bt['mask'].sum()),1)
        self.assertFalse(bt['tgt'].is_inference())
        self.assertEqual(bt['nxt'][0,0].item(),11)
        self.assertEqual(bt['feats']['final'][0,0].tolist(),[1.,2.])
        self.assertEqual(bt['tgt'][0,0].tolist(),[3.,4.])
        layer=torch.nn.Linear(2,3);layer(bt['feats']['final']).sum().backward()
        self.assertIsNotNone(layer.weight.grad)

    def test_cap_and_eos_slice_ids_and_states_together(self):
        import torch
        r=TraceRecorder();r.prefill(torch.tensor([[1,2]]),torch.zeros(1,2,2))
        r.verified(torch.tensor([[3,9,5]]),0,2,torch.tensor([[0,1,2]]),torch.arange(6.).reshape(1,3,2),2,0)
        t=r.finish(torch.tensor([[1,2,3,9,5]]),torch.tensor([[6]]),'token_cap')
        cap=t.useful_prefix(2,1,9);eos=t.useful_prefix(2,9,9)
        self.assertEqual(cap.tokens.tolist(),[[1,2,3]]);self.assertEqual(cap.hidden.shape[1],3)
        self.assertEqual(eos.tokens.tolist(),[[1,2,3,9]]);self.assertEqual(len(eos.provenance),4)
        self.assertEqual(eos.raw_length,5);self.assertEqual(eos.useful_stop,'eos')
        t.available[0,1]=False
        with self.assertRaises(ValueError):t.training_batch(2)

    def test_invalid_or_unverified_path_is_rejected(self):
        import torch
        r=TraceRecorder();r.prefill(torch.tensor([[1]]),torch.zeros(1,1,2))
        with self.assertRaises(ValueError):r.verified(torch.tensor([[2,3]]),0,1,torch.tensor([[0,-1]]),torch.zeros(1,2,2),1,0)

    def test_pinned_copy_has_capture_only_insertions(self):
        p=Path('/tmp/online-eagle-upstream/eagle/model/ea_model.py')
        if not p.exists():self.skipTest('pinned source not available')
        original,source=instrument_source(p.read_text())
        self.assertIn('def eagenerate(',original);self.assertIn('def _captured_eagenerate(',source)
        self.assertEqual(source.count('collector.verified('),1)
        self.assertEqual(source.count('collector.prefill('),1)
        self.assertEqual(source.count('collector.finish('),3)
        compile(source,'copied_eagenerate','exec')


if __name__=='__main__':unittest.main()

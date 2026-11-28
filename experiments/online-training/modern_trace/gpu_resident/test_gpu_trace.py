import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from trace_buffer import VerifiedTrace
from gpu_trace import GPUVerifiedTrace


class GPUTraceTests(unittest.TestCase):
    def test_tensor_parity_pending_eos_cap_and_single_finalize(self):
        for cap,body in [(64,[2]),(64,[2,3,6,4]),(2,[2,3,4]),(0,[2])]:
            ids=torch.tensor([0,2,4]);support=torch.tensor([1,0,1,0,1,0,0],dtype=torch.bool)
            cpu=VerifiedTrace(ids,7,6,cap,True);gpu=GPUVerifiedTrace(ids,support,6,cap,True)
            prompt=torch.tensor([[1,5,1,5]]);aux=torch.randn(1,4,6);prefill=torch.zeros(1,4,7);prefill[0,-1,2]=4
            for trace in (cpu,gpu):trace.prefill(prompt,aux,prefill)
            labels=body[1:]+[4];logits=torch.zeros(len(body),7)
            for j,label in enumerate(labels):logits[j,label]=4
            states=torch.randn(1,len(body),6)
            cpu.commit(torch.tensor(body),states,logits,0,len(body)-1)
            gpu.commit(torch.tensor(body),states,logits,0,len(body)-1,body)
            a,b=cpu.finalize(),gpu.finalize()
            for key in ('tokens','aux','target_positions','probabilities','full_argmax','membership','ordered_target_ids','validation_full_logits'):
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            self.assertEqual(a['compact_tensor_bytes'],b['compact_tensor_bytes'])
            self.assertIs(b,gpu.finalize());self.assertEqual(b['final_materializations'],1)
            self.assertEqual(b['per_cycle_bulk_host_copies'],0)
    def test_pending_correction_is_not_precommitted(self):
        ids=torch.tensor([0,2,4]);support=torch.tensor([1,0,1,0,1,0,0],dtype=torch.bool)
        trace=GPUVerifiedTrace(ids,support,6,64)
        logits=torch.zeros(1,4,7);logits[0,-1,2]=5
        trace.prefill(torch.tensor([[1,5,1,5]]),torch.zeros(1,4,6),logits)
        nextlogits=torch.zeros(1,7);nextlogits[0,4]=5
        trace.commit(torch.tensor([2]),torch.zeros(1,1,6),nextlogits,0,0,[2])
        record=trace.finalize();self.assertEqual(record['full_argmax'].tolist(),[[2]])
        self.assertEqual(record['tokens'][0,-1].item(),2)


if __name__=='__main__':unittest.main()

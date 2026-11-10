import sys
from pathlib import Path
import unittest
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'modern_pair'))
from training_interface import token_ttt,known_response_mask
from trace_buffer import VerifiedTrace
from compact_objective import compact_token_ttt,dense_validation_logits,validate_compact


def logits_for(labels,vocab=7):
    x=torch.full((len(labels),vocab),-3.)
    for row,label in enumerate(labels):x[row,label]=4.
    return x


def fixture(cap=3,eos=6,continuation=(2,3,4)):
    mapping=torch.tensor([0,2,4]);trace=VerifiedTrace(mapping,7,eos,cap,True)
    prompt=torch.tensor([[1,5,1,5]])
    trace.prefill(prompt,torch.arange(4.)[None,:,None].expand(1,4,6).clone(),logits_for([1,1,1,2])[None])
    if continuation:
        n=len(continuation);next_labels=list(continuation[1:])+[1]
        trace.commit(torch.tensor(continuation),torch.arange(4.,4+n)[None,:,None].expand(1,n,6).clone(),logits_for(next_labels),step=0,accepted_extension=n-1)
    return trace


class Fake(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer('t2d',torch.tensor([1,0,1,0,1,0,0],dtype=torch.bool))
        self.combine=nn.Linear(6,4);self.embed=nn.Embedding(7,4);self.project=nn.Linear(4,3,bias=False)
    def combine_hidden_states(self,x):return self.combine(x)
    def prepare_decoder_attention_mask(self,*args):return None
    def embed_input_ids(self,x):return self.embed(x)
    def encode_layers(self,embed,hidden,cache,*args):
        result=torch.tanh(hidden+.1*embed)
        return result,[cache[0]+[result],cache[1]+[result]]
    def compute_logits(self,x):return self.project(x)


class TraceTests(unittest.TestCase):
    def test_zero_extension_and_pending_correction(self):
        trace=fixture(cap=64,continuation=())
        trace.commit(torch.tensor([2]),torch.ones(1,1,6)*4,logits_for([4]),step=0,accepted_extension=0)
        one=trace.finalize();self.assertEqual(one['full_argmax'].tolist(),[[2]])
        self.assertEqual(one['target_positions'].tolist(),[3]);self.assertEqual(one['aux'].shape[1],5)
        trace.commit(torch.tensor([4]),torch.ones(1,1,6)*5,logits_for([1]),step=1,accepted_extension=0)
        two=trace.finalize();self.assertEqual(two['full_argmax'].tolist(),[[2,4]])
        self.assertEqual(two['target_positions'].tolist(),[3,4]);self.assertEqual(two['tokens'][0,-2:].tolist(),[2,4])

    def test_eos_cap_and_empty_response_joint_alignment(self):
        eos=fixture(cap=64,eos=6,continuation=(2,3,6,4)).finalize()
        self.assertEqual(eos['tokens'][0,-3:].tolist(),[2,3,6]);self.assertEqual(eos['aux'].shape[1],7)
        self.assertEqual(eos['probabilities'].shape[1],3);self.assertEqual(eos['stop_reason'],'eos')
        cap=fixture(cap=2,continuation=(2,3,4)).finalize()
        self.assertEqual(cap['tokens'].shape[1],6);self.assertEqual(cap['aux'].shape[1],6)
        self.assertEqual(cap['target_positions'].tolist(),[3,4]);self.assertEqual(cap['stop_reason'],'cap')
        empty=fixture(cap=0).finalize();self.assertEqual(empty['tokens'].shape[1],4)
        self.assertEqual(empty['probabilities'].shape[1],0);self.assertEqual(empty['target_positions'].numel(),0)

    def test_compact_dense_loss_all_gradients_and_depth_alignment(self):
        torch.manual_seed(0);record=fixture().finalize();model=Fake();dense=dense_validation_logits(record,7,'cpu')
        a,info=compact_token_ttt(model,record,3);ga=torch.autograd.grad(a,tuple(model.parameters()))
        b,reference=token_ttt(model,record['aux'],record['tokens'],dense,4,3);gb=torch.autograd.grad(b,tuple(model.parameters()))
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        for x,y in zip(ga,gb):torch.testing.assert_close(x,y,rtol=0,atol=0)
        self.assertEqual(info['active_counts'],[2,2,2]);self.assertEqual(info['response_known_counts'],[3,3,3])
        self.assertEqual(info['full_batch_sequence_denominator'],7);self.assertEqual(reference['active_counts'],info['active_counts'])
        for depth in range(3):
            mask=known_response_mask(7,4,depth).squeeze()
            for j in mask.nonzero().flatten():
                source=int(j)+depth+1;column=(record['target_positions']==source).nonzero().item()
                self.assertEqual(int(record['full_argmax'][0,column]),int(record['tokens'][0,int(j)+depth+2]))

    def test_missing_labels_oov_and_wrong_normalization_rejected(self):
        record=fixture().finalize();model=Fake();self.assertEqual(record['membership'].tolist(),[[True,False,True]])
        bad=dict(record);bad['membership']=torch.ones_like(record['membership'])
        with self.assertRaises(ValueError):validate_compact(bad,model.t2d)
        bad=dict(record);bad['target_positions']=record['target_positions'][:-1]
        with self.assertRaises(ValueError):validate_compact(bad,model.t2d)
        bad=dict(record);bad['probabilities']=record['probabilities']*.5
        with self.assertRaises(AssertionError):validate_compact(bad,model.t2d)
        bad=dict(record);bad['ordered_target_ids']=torch.tensor([2,0,4])
        with self.assertRaises(ValueError):validate_compact(bad,model.t2d)

    def test_full_sequence_denominator_including_masked_zeros(self):
        class Constant(Fake):
            def __init__(self):super().__init__();self.z=nn.Parameter(torch.tensor([1.,0.,-1.]))
            def compute_logits(self,x):return self.z.expand(x.shape[0],x.shape[1],3)
        model=Constant();record=fixture().finalize();loss,info=compact_token_ttt(model,record,1)
        p=record['probabilities'][0];expected=-(p[[0,2]]*model.z.log_softmax(-1)).sum()/7
        torch.testing.assert_close(loss,expected);self.assertEqual(info['active_counts'],[2])


if __name__=='__main__':unittest.main()

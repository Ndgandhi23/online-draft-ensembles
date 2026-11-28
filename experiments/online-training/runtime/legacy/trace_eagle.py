"""Verified target-feature trace for pinned official EAGLE1, without teacher replay.

The official loop is copied dynamically with capture/return insertions only.
No shared upstream file, helper, verification rule, sampling or tree is modified.
"""
import ast
from dataclasses import dataclass,replace
import difflib
import hashlib
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import textwrap
import time

PIN='4a9cf3a1f6cd4a294e6d30a4e7c77cba246d7ca5'
SOURCE_SHA='029a983f600e77f37338a0d9b56a2529ffbb17224c0edc0fa531ab73c813f8bb'
UTILS_SHA='9c189c18c744ad9c247ca518a6248de23c37a4a356817726d9c61c0bca68f904'


@dataclass
class FeatureTrace:
    tokens:object
    hidden:object
    available:object
    provenance:list
    cycles:list
    pending_correction:object
    stop_reason:str
    raw_length:int
    capture_host_seconds:float
    capture_cuda_ms:float
    useful_stop:str=None

    def useful_prefix(self,prompt_length,limit,eos_id):
        if limit<0 or not 0<=prompt_length<=self.tokens.shape[1]:raise ValueError('invalid useful cap')
        end=min(self.tokens.shape[1],prompt_length+limit);reason='token_cap' if end<self.tokens.shape[1] else self.stop_reason
        response=self.tokens[0,prompt_length:end].tolist()
        if eos_id in response:end=prompt_length+response.index(eos_id)+1;reason='eos'
        return replace(self,tokens=self.tokens[:,:end],hidden=self.hidden[:,:end],available=self.available[:,:end],
            provenance=self.provenance[:end],useful_stop=reason)

    def training_batch(self,prompt_length):
        import torch
        L=self.tokens.shape[1]
        if not 2<=prompt_length<L:raise ValueError('need a completed nonempty response')
        if not bool(self.available[:,:max(L-1,0)].all()):raise ValueError('missing required verified teacher features')
        # Clone outside inference_mode so frozen anchors can participate in autograd.
        with torch.inference_mode(False):
            hidden=self.hidden.detach().clone()
            nxt=self.tokens[:,1:].detach().to(hidden.device).clone()
            mask=torch.zeros((1,L-1),dtype=torch.bool,device=hidden.device)
            mask[:,prompt_length-2:L-2]=True
        return dict(nxt=nxt,feats={'final':hidden[:,:-1]},tgt=hidden[:,1:],mask=mask)


class TraceRecorder:
    def __init__(self):
        self.token_parts=[];self.hidden_parts=[];self.provenance=[];self.cycles=[];self.host_seconds=0.;self.events=[]

    def _start(self,hidden):
        import torch
        start=time.perf_counter();events=None
        if hidden.is_cuda:
            with torch.cuda.device(hidden.device):
                events=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True));events[0].record()
        return start,events

    def _end(self,start,events):
        if events:
            import torch
            events[1].record(torch.cuda.current_stream(events[0].device));self.events.append(events)
        self.host_seconds+=time.perf_counter()-start

    def prefill(self,tokens,hidden):
        import torch
        if self.token_parts or hidden.shape[:2]!=tokens.shape:raise ValueError('prefill alignment')
        start,events=self._start(hidden)
        with torch.inference_mode(False):
            self.token_parts.append(tokens.detach().clone());self.hidden_parts.append(hidden.detach().clone())
        self.provenance.extend(dict(position=i,source='target_prefill_normalized',cycle=-1,tree_node=None) for i in range(tokens.shape[1]))
        self._end(start,events)

    def verified(self,candidates,best,accepted,retrieve,hidden,previous_length,cycle):
        import torch
        start,events=self._start(hidden);best=int(best);accepted=int(accepted);count=accepted+1
        if accepted<0 or previous_length!=len(self.provenance):raise ValueError('noncausal trace length')
        selected=retrieve[best,:count]
        if selected.numel()!=count or bool((selected<0).any()):raise ValueError('incomplete verified path')
        with torch.inference_mode(False):
            got=hidden.index_select(1,selected.to(hidden.device)).detach().clone()
            ids=candidates[None,best,:count].detach().to(self.token_parts[0].device).clone()
        nodes=selected.tolist()
        self.hidden_parts.append(got);self.token_parts.append(ids)
        self.provenance.extend(dict(position=previous_length+j,source='target_verified_tree_normalized',cycle=cycle,tree_node=node) for j,node in enumerate(nodes))
        self.cycles.append(dict(cycle=cycle,previous_length=previous_length,accepted_draft_tokens=accepted,emitted_tokens=count,
            output_positions=list(range(previous_length,previous_length+count)),tree_nodes=nodes))
        self._end(start,events)

    def finish(self,tokens,pending,reason):
        import torch
        start=time.perf_counter()
        with torch.inference_mode(False):
            ids=torch.cat(self.token_parts,1);hidden=torch.cat(self.hidden_parts,1)
            available=torch.ones(ids.shape,dtype=torch.bool,device=hidden.device)
        if not torch.equal(ids,tokens) or hidden.shape[:2]!=tokens.shape:raise AssertionError('collector changed/misaligned official output')
        for a,b in self.events:b.synchronize()
        cuda_ms=sum(a.elapsed_time(b) for a,b in self.events)
        self.host_seconds+=time.perf_counter()-start
        return FeatureTrace(ids,hidden,available,self.provenance,self.cycles,pending.detach().clone(),reason,ids.shape[1],self.host_seconds,cuda_ms)


def instrument_source(text):
    module=ast.parse(text);cls=next(n for n in module.body if isinstance(n,ast.ClassDef) and n.name=='EaModel')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='eagenerate')
    original=textwrap.dedent('\n'.join(text.splitlines()[node.lineno-1:node.end_lineno]))+'\n'
    source=original.replace('def eagenerate(','def _captured_eagenerate(',1)
    source=source.replace('    tree_choices=mc_sim_7b_63,','    tree_choices=mc_sim_7b_63,\n    collector=None,',1)
    source=source.replace('    new_token = 0','    collector.prefill(input_ids, hidden_state)\n    new_token = 0',1)
    needle='        input_ids, tree_logits, new_token, hidden_state, sample_token = update_inference_inputs('
    if source.count(needle)!=1:raise ValueError('unexpected official update loop')
    source=source.replace(needle,'        collector.verified(candidates, best_candidate, accept_length, tree_buffers["retrieve_indices"], hidden_state_new, input_ids.shape[1], idx)\n'+needle)
    for condition,reason in [('self.tokenizer.eos_token_id in input_ids[0, input_len:].tolist()','eos'),('new_token > max_new_tokens','token_cap'),('input_ids.shape[1] > max_length','length_cap')]:
        old='        if '+condition+':\n            return input_ids'
        if old not in source:raise ValueError('unexpected official stop rule')
        source=source.replace(old,'        if '+condition+':\n            return collector.finish(input_ids, sample_token, "'+reason+'")')
    if source.count('collector.prefill')!=1 or source.count('collector.verified')!=1 or source.count('collector.finish')!=3:raise AssertionError('capture insertion mismatch')
    return original,source


def build_collector(upstream,diff_path=None):
    import importlib
    import sys
    upstream=Path(upstream);path=upstream/'eagle/model/ea_model.py';utils=upstream/'eagle/model/utils.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SOURCE_SHA or hashlib.sha256(utils.read_bytes()).hexdigest()!=UTILS_SHA:
        raise ValueError('unsupported upstream source; requires pinned EAGLE1 files')
    sys.path.insert(0,str(upstream));official=importlib.import_module('eagle.model.ea_model')
    if Path(official.__file__).resolve()!=path.resolve():raise ValueError('unexpected imported upstream module')
    original,source=instrument_source(path.read_text())
    if diff_path is not None:
        Path(diff_path).write_text(''.join(difflib.unified_diff(original.splitlines(True),source.splitlines(True),fromfile='pinned_official_eagenerate',tofile='capture_only_copy')))
    namespace=vars(official).copy();exec('@torch.no_grad()\n'+source,namespace)
    copied=namespace['_captured_eagenerate']
    def collect(model,ids,**kwargs):
        if ids.shape[0]!=1:raise ValueError('collector supports batch1 only')
        recorder=TraceRecorder();result=copied(model,ids,collector=recorder,**kwargs)
        if result is None:raise RuntimeError('official decoder returned None: no completed trace')
        return result
    return collect


def main():
    import argparse,json,subprocess,sys
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path)
    ap.add_argument('--upstream',type=Path,default=Path('/tmp/online-eagle-upstream'))
    a=ap.parse_args();root=Path(__file__).resolve().parent
    def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if a.prepare:
        m=dict(kind='two-prompt verified target-feature collector feasibility only',tokens=32,seed=0,
            prompts=['USER: Compute 17 + 28. Explain briefly. ASSISTANT:',
                     'USER: Write a SQL query to sum amount by customer_id in orders. ASSISTANT:'],
            source_sha256={Path(__file__).name:sha(__file__),'adapter_export.py':sha(root/'adapter_export.py')},
            upstream_commit=PIN,upstream_sha256={'ea_model.py':SOURCE_SHA,'utils.py':UTILS_SHA},
            dtype='float32 target and draft',logical_device_map='embed/layers0..15/lm cuda0; layers16..31/norm/draft cuda1',
            hidden_tolerance=dict(rtol=2e-4,atol=2e-4),
            costs='Official baseline and traced decoder separately fully synchronized; target full-forward and label comparisons validation only, separately timed; capture and materialization charged.')
        a.manifest.parent.mkdir(parents=True,exist_ok=True)
        with a.manifest.open('x') as f:json.dump(m,f,indent=2)
        print(a.manifest);return
    if a.output is None or a.output.exists():raise ValueError('fresh output directory required')
    m=json.loads(a.manifest.read_text())
    for name,h in m['source_sha256'].items():
        if sha(root/name)!=h:raise ValueError('collector source changed '+name)
    commit=subprocess.check_output(['git','-C',str(a.upstream),'rev-parse','HEAD'],text=True).strip()
    if commit!=PIN:raise ValueError('wrong upstream commit')
    a.output.mkdir(parents=True);(a.output/'manifest.json').write_text(a.manifest.read_text())
    import torch
    import torch.nn.functional as F
    from adapter_export import export_state
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(m['seed'])
    sys.path.insert(0,str(a.upstream))
    from eagle.model.ea_model import EaModel
    from eagle.model.utils import reset_tree_mode
    def sync():
        for device in [0,1]:torch.cuda.synchronize(device)
    mapping={'model.embed_tokens':0,'model.norm':1,'lm_head':0}
    mapping.update({'model.layers.'+str(i):0 if i<16 else 1 for i in range(32)})
    cache=root.parent/'MoEficationSetUp/cache';start=time.perf_counter()
    server=EaModel.from_pretrained(base_model_path=str(cache/'vicuna'),ea_model_path=str(cache/'eagle_head'),torch_dtype=torch.float32,device_map=mapping,local_files_only=True).eval()
    public=torch.load(cache/'eagle_head/pytorch_model.bin',map_location='cpu',weights_only=True)
    checkpoint=torch.load(cache/'ckpt/e9_T1_12k.pt',map_location='cpu',weights_only=True)
    server.ea_layer.load_state_dict(export_state(public,checkpoint),strict=True)
    for p in server.parameters():p.requires_grad_(False)
    collect=build_collector(a.upstream,a.output/'capture_only.diff');sync();setup_seconds=time.perf_counter()-start
    results=dict(manifest=m,setup_seconds=setup_seconds,devices=[torch.cuda.get_device_name(i) for i in [0,1]],
        strict_cuda_determinism=torch.are_deterministic_algorithms_enabled(),rows=[],output_equivalence=True,hidden_allclose=True,greedy_labels_exact=True)
    def save():
        (a.output/'results.json').write_text(json.dumps(results,indent=2))
    for index,prompt in enumerate(m['prompts']):
        ids=server.tokenizer(prompt,return_tensors='pt').input_ids.to('cuda:0');P=ids.shape[1]
        # Excluded official warmup allocates reusable KV and tree buffers.
        sync();start=time.perf_counter();server.eagenerate(ids,max_new_tokens=m['tokens']-1);sync();warm=time.perf_counter()-start
        sync();start=time.perf_counter();official=server.eagenerate(ids,max_new_tokens=m['tokens']-1);sync();official_seconds=time.perf_counter()-start
        sync();start=time.perf_counter();trace=collect(server,ids,max_new_tokens=m['tokens']-1);sync();trace_seconds=time.perf_counter()-start
        equal=torch.equal(official,trace.tokens)
        useful=trace.useful_prefix(P,m['tokens'],server.tokenizer.eos_token_id)
        sync();start=time.perf_counter();reset_tree_mode(server)
        with torch.no_grad():
            reference=server.base_model.model(input_ids=trace.tokens,use_cache=False,output_hidden_states=False).last_hidden_state.detach().to(trace.hidden.device)
        sync();reference_seconds=time.perf_counter()-start
        difference=(trace.hidden-reference).abs();close=torch.allclose(trace.hidden,reference,**m['hidden_tolerance'])
        sync();start=time.perf_counter()
        with torch.no_grad():
            h=useful.hidden[:,P-1:-1].to(server.base_model.lm_head.weight.device)
            labels=F.linear(h,server.base_model.lm_head.weight).argmax(-1)
            actual=useful.tokens[:,P:].to(labels.device)
            exact=torch.equal(labels,actual)
        sync();label_seconds=time.perf_counter()-start
        sync();start=time.perf_counter();batch=useful.training_batch(P);sync();materialization_seconds=time.perf_counter()-start
        row=dict(prompt_index=index,prompt=prompt,prompt_tokens=P,raw_response_tokens=trace.tokens.shape[1]-P,useful_response_tokens=useful.tokens.shape[1]-P,
            raw_token_ids=trace.tokens[0,P:].tolist(),useful_token_ids=useful.tokens[0,P:].tolist(),raw_output_equal_official=equal,
            hidden_allclose=close,max_hidden_abs_difference=float(difference.max()),greedy_labels_exact=exact,label_count=actual.numel(),
            available_through_required_Lminus2=bool(useful.available[:,:-1].all()),all_normalized_positions_available=bool(trace.available.all()),
            trace_feature_bytes=trace.hidden.numel()*trace.hidden.element_size(),cycles=trace.cycles,pending_correction_not_output=trace.pending_correction.tolist(),
            zero_draft_extension_cycles=sum(c['accepted_draft_tokens']==0 for c in trace.cycles),warmup_seconds=warm,
            official_decoder_seconds=official_seconds,traced_decoder_seconds=trace_seconds,capture_host_seconds=trace.capture_host_seconds,
            capture_cuda_event_ms=trace.capture_cuda_ms,training_materialization_seconds=materialization_seconds,
            diagnostic_full_teacher_forward_seconds=reference_seconds,diagnostic_label_check_seconds=label_seconds,
            training_mask_positions=batch['mask'][0].nonzero().flatten().tolist(),stop_reason=trace.stop_reason,useful_stop=useful.useful_stop)
        results['rows'].append(row);results['output_equivalence'] &= equal;results['hidden_allclose'] &= close;results['greedy_labels_exact'] &= exact;save()
        if not equal or not close or not exact:raise AssertionError('collector verification failed; partial results retained')
        sync();start=time.perf_counter()
        torch.save(dict(tokens=trace.tokens.cpu(),hidden=trace.hidden.cpu(),available=trace.available.cpu(),provenance=trace.provenance,cycles=trace.cycles,pending_correction=trace.pending_correction.cpu(),prompt_length=P),a.output/f'prompt{index}_trace.pt')
        row['artifact_copy_and_save_seconds']=time.perf_counter()-start;save()
        print('TRACE_PASSED',index,'raw/useful',row['raw_response_tokens'],row['useful_response_tokens'],'max_hdiff',row['max_hidden_abs_difference'],'zero_extension_cycles',row['zero_draft_extension_cycles'],flush=True)
        del reference,difference,batch,trace,useful
    results['caveats']=['Two synthetic development prompts,32 useful tokens; feasibility only.',
        'Capture copies/gathers,provenance synchronization and materialization are charged; not free.',
        'Baseline/traced timing single ordered pair,not a speed comparison.',
        'Full teacher forward is validation only and never supplies collected/training features.',
        'No online training update,live speedup or sealed evaluation in this collector test.'];save()


if __name__=='__main__':main()

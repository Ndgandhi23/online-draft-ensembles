"""Read-only audit of collector numerical differences; no revised gate or updates."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import difflib
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
import traceback
import torch
from transformers import LlamaConfig

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'modern_pair'))
from import_official import load_eagle3
from training_interface import load_training_class,align_rope_to_deployed_config,add_adapters,token_ttt
from trace_buffer import VerifiedTrace
from capture_generator import instrument_official
from compact_objective import compact_token_ttt,move_record,dense_validation_logits
from feasibility import alignment,useful


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class HookCheckedTrace(VerifiedTrace):
    def __init__(self,*args,raw_hooks,**kwargs):
        super().__init__(*args,**kwargs)
        self.raw_hooks=raw_hooks
        self.hook_checks=[]

    def _check(self,aux,indices,phase,step):
        widths=[self.raw_hooks[index].shape[-1] for index in (1,13,24)]
        pieces=aux.split(widths,dim=-1)
        for index,piece in zip((1,13,24),pieces):
            raw=self.raw_hooks[index]
            expected=raw if indices is None else raw[:,indices]
            exact=torch.equal(piece,expected)
            self.hook_checks.append(dict(phase=phase,step=step,raw_decoder_layer=index,
                raw_shape=list(raw.shape),selected_shape=list(piece.shape),
                selected_tree_indices=None if indices is None else indices.detach().cpu().tolist(),
                bitwise_equal=exact,max_absolute=float((piece-expected).abs().max())))
            if not exact:raise AssertionError('captured auxiliary layer/path differs from independent raw hook')

    @torch.no_grad()
    def prefill(self,tokens,aux,full_logits):
        self._check(aux,None,'prefill',None)
        return super().prefill(tokens,aux,full_logits)

    @torch.no_grad()
    def commit(self,tokens,aux,full_logits,step=None,accepted_extension=None,raw_indices=None):
        if raw_indices is None:raise ValueError('audit requires original committed tree indices')
        self._check(aux,raw_indices,'committed_tree',step)
        return super().commit(tokens,aux,full_logits,step,accepted_extension)


def hook_instrument(server,collector,path):
    _,metadata=instrument_official(server,collector,path/'base_copy')
    original=(path/'base_copy/captured_eagle_generate.py').read_text()
    old='            step=int(step), accepted_extension=int(accept_length),'
    new=old+'\n            raw_indices=retrieve_indices[best_candidate, : int(accept_length) + 1],'
    if original.count(old)!=1:raise ValueError('audit insertion point changed')
    captured=original.replace(old,new)
    path.mkdir(parents=True,exist_ok=True)
    (path/'hook_checked_eagle_generate.py').write_text(captured)
    (path/'hook_only.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),captured.splitlines(True),fromfile='capture_only',tofile='capture_with_independent_hook_indices')))
    namespace=dict(inspect.unwrap(type(server).eagle_generate).__globals__)
    namespace['_verified_collector']=collector
    exec(compile(captured,str(path/'hook_checked_eagle_generate.py'),'exec'),namespace)
    return namespace['eagle_generate'].__get__(server,type(server)),metadata


def numerical(captured,reference,prompt_length):
    delta=(captured-reference).float();absolute=delta.abs()
    close=torch.isclose(captured,reference,rtol=2e-4,atol=2e-4)
    per_token=delta.norm(dim=-1)/reference.float().norm(dim=-1).clamp_min(1e-30)
    coordinates=(~close).nonzero()
    failures=[]
    for coordinate in coordinates.cpu().tolist():
        index=tuple(coordinate);c=float(captured[index]);r=float(reference[index])
        failures.append(dict(coordinate=coordinate,region='prefill' if coordinate[1]<prompt_length else 'committed_response',
                             captured=c,reference=r,absolute_difference=abs(c-r),old_allowed_tolerance=2e-4+2e-4*abs(r)))
    max_flat=int(absolute.argmax());max_coordinate=[];remaining=max_flat
    for dim in reversed(absolute.shape):max_coordinate.insert(0,remaining%dim);remaining//=dim
    index=tuple(max_coordinate)
    return dict(old_allclose=bool(close.all()),rtol=2e-4,atol=2e-4,elements=absolute.numel(),
                max_absolute=float(absolute.max()),relative_l2=float(delta.norm()/reference.float().norm()),
                maximum_reference_absolute=float(reference.abs().max()),reference_rms=float(reference.float().square().mean().sqrt()),
                maximum_per_token_relative_l2=float(per_token.max()),maximum_per_token_index=int(per_token.argmax()),
                global_max_difference_coordinate=max_coordinate,global_max_difference_reference=float(reference[index]),global_max_difference_captured=float(captured[index]),
                old_gate_failure_count=len(failures),old_gate_failures=failures)


def gradient_difference(captured,reference):
    diff=captured-reference;reference_norm=float(reference.norm());captured_norm=float(captured.norm())
    return dict(max_absolute=float(diff.abs().max()),relative_l2=float(diff.norm())/reference_norm if reference_norm else (0. if captured_norm==0 else None),
                reference_norm=reference_norm,captured_norm=captured_norm,
                zero_reference_nonzero_captured=reference_norm==0 and captured_norm!=0,
                bitwise_equal=torch.equal(captured,reference))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    if args.output_dir.exists():raise ValueError('fresh numerical audit directory required')
    previous_path=HERE/'feasibility_manifest_v1.json';manifest=json.loads(previous_path.read_text())
    for filename,expected in manifest['local_source_sha256'].items():
        if sha(filename)!=expected:raise ValueError('v1 source changed: '+filename)
    args.output_dir.mkdir(parents=True)
    result=dict(audit_completed=False,optimizer_steps=0,new_threshold_adopted=False,parent_gate_decision='PENDING',
                original_manifest_sha256=sha(previous_path),v1_result_sha256=sha(HERE/'feasibility_v1/results.json'),
                audit_source_sha256=sha(__file__),rows=[],gradient_effects=[],reference_is_diagnostic_only=True)
    output=args.output_dir/'results.json'
    def save():output.write_text(json.dumps(result,indent=2))
    try:
        torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(0)
        source=manifest['source_path'];paths={entry['role']:entry['local_dir'] for entry in manifest['models']}
        server=load_eagle3(source).from_pretrained(base_model_path=paths['target'],eagle_model_path=paths['draft'],
                 torch_dtype=torch.float32,device_map={'':0},local_files_only=True,**manifest['tree']).eval()
        for parameter in server.base_model.parameters():parameter.requires_grad_(False)
        actual=torch.arange(32000,device='cuda')+server.eagle_layer.d2t
        if not torch.equal(actual,server.eagle_layer.t2d.nonzero().flatten()):raise AssertionError('ordered support differs')
        result['gpu']=torch.cuda.get_device_name()
        records=[];references=[]
        for prompt in manifest['prompts']:
            text=server.tokenizer.apply_chat_template(prompt['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=server.tokenizer(text,return_tensors='pt',add_special_tokens=False).input_ids.cuda();P=ids.shape[1]
            original=server.eagle_generate(ids,max_new_tokens=63,max_length=512,log=True)
            raw_hooks={};hooks=[];forward_count={'count':0}
            for layer_index in (1,13,24):
                def raw_hook(module,inputs,out,index=layer_index):
                    raw_hooks[index]=(out[0] if isinstance(out,tuple) else out).detach().clone()
                hooks.append(server.base_model.model.layers[layer_index].register_forward_hook(raw_hook))
            def count(*unused):forward_count['count']+=1
            hooks.append(server.base_model.model.register_forward_pre_hook(count))
            collector=HookCheckedTrace(actual,len(server.eagle_layer.t2d),server.tokenizer.eos_token_id,64,True,raw_hooks=raw_hooks)
            copied,source_info=hook_instrument(server,collector,args.output_dir/prompt['id'])
            captured=copied(ids,max_new_tokens=63,max_length=512,log=True)
            for hook in hooks:hook.remove()
            record=collector.finalize()
            if not torch.equal(original[0],captured[0]) or original[3]!=captured[3]:raise AssertionError('audit capture changed official raw output')
            if forward_count['count']!=1+len(captured[3]):raise AssertionError('audit collector made extra target forwards')
            previous=torch.load(HERE/'feasibility_v1'/(prompt['id']+'_compact.pt'),map_location='cpu',weights_only=True)
            equality={key:torch.equal(record[key],previous[key]) for key in ('tokens','aux','probabilities','full_argmax','membership','target_positions')}
            if not equality['tokens']:raise AssertionError('fixed probe useful output changed')
            alignment(record,3)
            # The full-sequence target is diagnostic only and never enters record.
            server.base_model.model.tree_mask=None;server.base_model.model.tree_mode=None
            with torch.no_grad():reference=server.base_model(record['tokens'].cuda(),output_hidden_states=True,use_cache=False)
            reference_aux=torch.cat(reference.hidden_states[:3],-1).detach();reference_logits=reference.logits.detach()
            captured_aux=record['aux'].cuda();known=record['target_positions'].cuda()
            captured_logits=record['validation_full_logits'].cuda();ref_known=reference_logits[:,known]
            layers=[]
            for index,(a,b) in enumerate(zip(captured_aux.split(2048,-1),reference_aux.split(2048,-1))):
                layers.append(dict(raw_decoder_layer=(1,13,24)[index],**numerical(a,b,P)))
            labels=ref_known.argmax(-1);members=server.eagle_layer.t2d[labels]
            mismatches=(labels.cpu()!=record['full_argmax']).nonzero().tolist()
            row=dict(prompt_id=prompt['id'],prompt_length=P,length=record['tokens'].shape[1],
                     raw_output_exact=True,raw_hook_all_bitwise_exact=all(x['bitwise_equal'] for x in collector.hook_checks),raw_hook_checks=collector.hook_checks,
                     target_forward_count=forward_count['count'],verification_cycles=len(captured[3]),same_v1_tensors=equality,
                     per_raw_layer=layers,known_full_logits=numerical(captured_logits,ref_known,P-1),
                     full_argmax_labels_exact=torch.equal(labels.cpu(),record['full_argmax']),
                     full_argmax_membership_exact=torch.equal(members.cpu(),record['membership']),label_disagreement_coordinates=mismatches,
                     captured_supported_targets=int(record['membership'].sum()),reference_supported_targets=int(members.sum()),known_logit_sequence_positions=record['target_positions'].tolist(),
                     conditional_probability_max_absolute=float((record['probabilities'].cuda()-ref_known.index_select(-1,actual).float().softmax(-1)).abs().max()),
                     reference_used_to_replace_capture=False,generator_source=source_info)
            result['rows'].append(row);save()
            records.append(record);references.append(dict(aux=reference_aux,logits=reference_logits))
            print('RAW_HOOK_AND_NUMERICAL_AUDIT_DONE',prompt['id'],'old_failures',sum(x['old_gate_failure_count'] for x in layers),flush=True)
            del original,captured,copied,collector,previous,reference,captured_aux,captured_logits,ref_known,labels,members
        cls=load_training_class(source);config=LlamaConfig.from_pretrained(paths['draft'])
        learner=cls(config).cuda().float().eval();learner.load_state_dict(server.eagle_layer.state_dict(),strict=True)
        result['rope_correction']=align_rope_to_deployed_config(learner)
        adapters=add_adapters(learner,rank=8);named=[(name,p) for name,p in learner.named_parameters() if p.requires_grad];params=[p for _,p in named]
        initial={name:layer.B.detach().clone() for name,layer in adapters.items()}
        for index,(record,reference) in enumerate(zip(records,references)):
            moved=move_record(record,'cuda');dense=dense_validation_logits(record,len(server.eagle_layer.t2d),'cuda')
            for state in ('checkpoint_zero_B','diagnostic_nonzero_B'):
                with torch.no_grad():
                    generator=torch.Generator().manual_seed(171)
                    for name,layer in adapters.items():layer.B.copy_(initial[name] if state=='checkpoint_zero_B' else torch.randn(layer.B.shape,generator=generator).to(layer.B.device)*1e-4)
                loss_capture,_=token_ttt(learner,moved['aux'],moved['tokens'],dense,record['prompt_length'],3)
                grad_capture=torch.autograd.grad(loss_capture,params)
                loss_compact,compact_info=compact_token_ttt(learner,moved,3)
                grad_compact=torch.autograd.grad(loss_compact,params)
                if not torch.equal(loss_capture,loss_compact) or any(not torch.equal(a,b) for a,b in zip(grad_capture,grad_compact)):
                    raise AssertionError('strict same-capture compact/dense loss/all-gradient parity regressed')
                loss_reference,reference_info=token_ttt(learner,reference['aux'],moved['tokens'],reference['logits'],record['prompt_length'],3)
                grad_reference=torch.autograd.grad(loss_reference,params)
                effects=[dict(name=name,**gradient_difference(a,b)) for (name,_),a,b in zip(named,grad_capture,grad_reference)]
                result['gradient_effects'].append(dict(prompt_id=manifest['prompts'][index]['id'],state=state,
                    same_capture_compact_loss_and_all_gradients_bitwise=True,
                    loss_capture=float(loss_capture.detach()),loss_full_reference=float(loss_reference.detach()),loss_absolute_difference=float((loss_capture-loss_reference).abs().detach()),
                    loss_relative_difference=float((loss_capture-loss_reference).abs().detach()/loss_reference.detach().abs()),
                    compact_info=compact_info,reference_info=reference_info,parameters=effects))
                save()
                del loss_capture,loss_compact,loss_reference,grad_capture,grad_compact,grad_reference
            print('GRADIENT_REFERENCE_EFFECT_DONE',manifest['prompts'][index]['id'],flush=True)
            del moved,dense
        with torch.no_grad():
            for name,layer in adapters.items():layer.B.copy_(initial[name])
        result['audit_completed']=True
        result['original_strict_aux_gate_all_pass']=all(x['old_allclose'] for row in result['rows'] for x in row['per_raw_layer'])
        result['original_strict_logit_gate_all_pass']=all(row['known_full_logits']['old_allclose'] for row in result['rows'])
        result['raw_outputs_labels_membership_and_hooks_all_exact']=all(row['raw_output_exact'] and row['raw_hook_all_bitwise_exact'] and row['full_argmax_labels_exact'] and row['full_argmax_membership_exact'] for row in result['rows'])
        save();print('READ_ONLY_AUDIT_COMPLETE_NO_NEW_GATE_ADOPTED',flush=True)
    except Exception as error:
        result['failure']=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc());save();raise


if __name__=='__main__':main()

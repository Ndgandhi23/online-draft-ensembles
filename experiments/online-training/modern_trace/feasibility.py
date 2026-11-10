"""Two-probe modern verified-feature collector validation; zero optimizer steps."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gc
import hashlib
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
from training_interface import load_training_class,align_rope_to_deployed_config,add_adapters,token_ttt,known_response_mask
from trace_buffer import VerifiedTrace
from capture_generator import instrument_official
from compact_objective import compact_token_ttt,move_record,dense_validation_logits


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def useful(raw,P,cap,eos):
    result=raw[0,P:].tolist()[:cap]
    return result[:result.index(eos)+1] if eos in result else result


def alignment(record,horizon=3):
    tokens=record['tokens'];P=record['prompt_length'];L=tokens.shape[1]
    lookup={int(position):column for column,position in enumerate(record['target_positions'])}
    counts=[]
    for depth in range(horizon):
        mask=known_response_mask(L,P,depth).squeeze(-1)[0]
        count=0
        for j in mask.nonzero().flatten().tolist():
            source=j+depth+1;label=j+depth+2
            if source not in lookup:raise AssertionError('unknown/padded target counted as known')
            if int(record['full_argmax'][0,lookup[source]])!=int(tokens[0,label]):raise AssertionError('depth/token target shift mismatch')
            count+=1
        counts.append(count)
    return counts


def difference(captured,reference):
    delta=(captured-reference).float()
    close=torch.isclose(captured,reference,rtol=2e-4,atol=2e-4)
    return dict(allclose=bool(close.all()),rtol=2e-4,atol=2e-4,max_absolute=float(delta.abs().max()),
                relative_l2=float(delta.norm()/reference.float().norm()),mismatch_count=int((~close).sum()),elements=delta.numel())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    if args.output_dir.exists():raise ValueError('fresh output directory required')
    manifest=json.loads(args.manifest.read_text())
    for filename,expected in manifest['local_source_sha256'].items():
        if sha(filename)!=expected:raise ValueError('source changed: '+filename)
    args.output_dir.mkdir(parents=True)
    result=dict(passed=False,optimizer_steps=0,manifest_sha256=sha(args.manifest),rows=[],
                data_source='Only official prefill plus committed verifier-tree states/logits; full-teacher passes diagnostic ONLY.',
                original_source_unchanged=True,full_teacher_reference_never_supplies_training_data=True)
    output=args.output_dir/'results.json'
    def save():output.write_text(json.dumps(result,indent=2))
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.manual_seed(0)
        source=manifest['source_path'];paths={entry['role']:entry['local_dir'] for entry in manifest['models']}
        start=time.perf_counter()
        server=load_eagle3(source).from_pretrained(base_model_path=paths['target'],eagle_model_path=paths['draft'],
                   torch_dtype=torch.float32,device_map={'':0},local_files_only=True,**manifest['tree']).eval()
        for parameter in server.base_model.parameters():parameter.requires_grad_(False)
        torch.cuda.synchronize()
        result['load_seconds']=time.perf_counter()-start
        result['gpu']=torch.cuda.get_device_name()
        actual=torch.arange(32000,device='cuda')+server.eagle_layer.d2t
        if not torch.equal(actual,server.eagle_layer.t2d.nonzero().flatten()):raise AssertionError('draft column order differs from sorted target support')
        result['mapping']=dict(target_vocab=len(server.eagle_layer.t2d),draft_vocab=len(actual),ordered_columns_exact=True,
                               d2t_is_offset_not_direct_id=True)
        captured_records=[]
        for prompt in manifest['prompts']:
            text=server.tokenizer.apply_chat_template(prompt['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=server.tokenizer(text,return_tensors='pt',add_special_tokens=False).input_ids.cuda();P=ids.shape[1]
            cap=manifest['useful_cap'];kwargs=dict(max_new_tokens=cap-1,max_length=manifest['max_length'],log=True)
            forwards={'value':0}
            def count_target(*unused):forwards['value']+=1
            hook=server.base_model.model.register_forward_pre_hook(count_target)
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            original=server.eagle_generate(ids,**kwargs);torch.cuda.synchronize();original_seconds=time.perf_counter()-start
            original_calls=forwards['value'];original_peak=torch.cuda.max_memory_allocated();forwards['value']=0
            collector=VerifiedTrace(actual,len(server.eagle_layer.t2d),server.tokenizer.eos_token_id,cap,True)
            copied,generator_source=instrument_official(server,collector,args.output_dir/'generator_copy')
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            captured=copied(ids,**kwargs);torch.cuda.synchronize();captured_seconds=time.perf_counter()-start
            captured_peak=torch.cuda.max_memory_allocated();captured_calls=forwards['value'];hook.remove()
            record=collector.finalize()
            if not torch.equal(original[0],captured[0]) or original[3]!=captured[3]:raise AssertionError('capture copy changed official raw generation')
            if original_calls!=captured_calls or captured_calls!=1+len(captured[3]):raise AssertionError('collector target forward count changed')
            expected=useful(original[0],P,cap,server.tokenizer.eos_token_id)
            if record['tokens'][0,P:].tolist()!=expected:raise AssertionError('joint useful token/state cap mismatch')
            target_start=time.perf_counter()
            reference=server.naive_generate(ids,max_new_tokens=cap-1,max_length=manifest['max_length']);torch.cuda.synchronize()
            if useful(reference,P,cap,server.tokenizer.eos_token_id)!=expected:raise AssertionError('speculative useful prefix differs from target greedy')
            if record['aux'].shape[-1]!=6144:raise AssertionError('collector did not capture three raw teacher auxiliary states')
            counts=alignment(record,3)
            if torch.is_inference(record['aux']):raise AssertionError('inference tensor unsafe for train autograd')
            production={key:value for key,value in record.items() if key!='validation_full_logits'}
            data_path=args.output_dir/(prompt['id']+'_compact.pt');torch.save(production,data_path)
            result['rows'].append(dict(prompt_id=prompt['id'],prompt_tokens=P,useful_tokens=len(expected),raw_tokens=original[0].shape[1]-P,
                raw_output_exact=True,target_greedy_useful_prefix_exact=True,all_depth_known_label_counts=counts,
                zero_accepted_extension_cycles=sum(length==0 for length in captured[3]),verification_cycles=len(captured[3]),
                original_target_forwards=original_calls,collector_target_forwards=captured_calls,no_extra_collector_target_forwards=True,
                original_generation_seconds=original_seconds,captured_generation_seconds=captured_seconds,target_greedy_diagnostic_seconds=time.perf_counter()-target_start,
                capture_only_seconds=record['capture_seconds'],capture_sync_wait_seconds=record['synchronization_wait_seconds'],
                compact_tensor_bytes=record['compact_tensor_bytes'],temporary_full_logit_bytes=record['temporary_full_logit_bytes'],
                original_peak_gpu_allocated_bytes=original_peak,collector_peak_gpu_allocated_bytes=captured_peak,
                compact_file=str(data_path),compact_file_sha256=sha(data_path),generator_source=generator_source,
                capture_stop_reason=record['stop_reason'],captured_input_token_ids=record['tokens'][0].tolist()))
            captured_records.append(record);save()
            print('CAPTURE_PASS',prompt['id'],'useful',len(expected),'cycles',len(captured[3]),flush=True)
            del original,captured,copied,collector,reference
            gc.collect();torch.cuda.empty_cache()
        # The dense and compact objectives use SAME captured states/full logits.
        # The full-sequence teacher diagnostic below has not run yet.
        cls=load_training_class(source);config=LlamaConfig.from_pretrained(paths['draft'])
        learner=cls(config).cuda().float().eval();learner.load_state_dict(server.eagle_layer.state_dict(),strict=True)
        result['rope_correction']=align_rope_to_deployed_config(learner)
        layers=add_adapters(learner,rank=8)
        named=[(name,p) for name,p in learner.named_parameters() if p.requires_grad];params=[p for _,p in named]
        initial_B={name:layer.B.detach().clone() for name,layer in layers.items()}
        result['compact_dense_parity']=[]
        for index,record in enumerate(captured_records):
            moved=move_record(record,'cuda');dense=dense_validation_logits(record,len(server.eagle_layer.t2d),'cuda')
            for state in ('checkpoint_zero_B','diagnostic_nonzero_B'):
                with torch.no_grad():
                    generator=torch.Generator().manual_seed(171)
                    for name,layer in layers.items():
                        layer.B.copy_(initial_B[name] if state=='checkpoint_zero_B' else torch.randn(layer.B.shape,generator=generator).to(layer.B.device)*1e-4)
                dense_loss,dense_info=token_ttt(learner,moved['aux'],moved['tokens'],dense,record['prompt_length'],3)
                dense_grad=torch.autograd.grad(dense_loss,params)
                compact_loss,compact_info=compact_token_ttt(learner,moved,3)
                compact_grad=torch.autograd.grad(compact_loss,params)
                grad_stats=[]
                for (name,_),a,b in zip(named,dense_grad,compact_grad):
                    grad_stats.append(dict(name=name,exact=torch.equal(a,b),max_absolute=float((a-b).abs().max()),norm=float(a.norm())))
                parity=dict(prompt_id=manifest['prompts'][index]['id'],state=state,loss_dense=float(dense_loss.detach()),loss_compact=float(compact_loss.detach()),
                            loss_exact=torch.equal(dense_loss,compact_loss),all_lora_gradients_exact=all(x['exact'] for x in grad_stats),gradients=grad_stats,
                            dense_info=dense_info,compact_info=compact_info)
                result['compact_dense_parity'].append(parity);save()
                if not parity['loss_exact'] or not parity['all_lora_gradients_exact']:raise AssertionError('compact/dense SAME-capture loss or LoRA gradients not bitwise equal')
                if dense_info['active_counts']!=compact_info['active_counts'] or dense_info['response_known_counts']!=compact_info['response_known_counts']:raise AssertionError('compact depth/membership masks differ')
                del dense_loss,compact_loss,dense_grad,compact_grad
            del moved,dense
            print('OBJECTIVE_ALL_GRADIENTS_PASS',manifest['prompts'][index]['id'],flush=True)
        with torch.no_grad():
            for name,layer in layers.items():layer.B.copy_(initial_B[name])
        result['no_optimizer_created_or_steps']=True
        # Diagnostic ONLY. Never replace any collected aux/probability/labels.
        result['full_teacher_diagnostics']=[]
        for index,record in enumerate(captured_records):
            server.base_model.model.tree_mask=None;server.base_model.model.tree_mode=None
            start=time.perf_counter()
            with torch.no_grad():reference=server.base_model(record['tokens'].cuda(),output_hidden_states=True,use_cache=False)
            aux_reference=torch.cat(reference.hidden_states[:3],-1)
            collected_aux=record['aux'].cuda();collected_full=record['validation_full_logits'].cuda()
            logits_reference=reference.logits[:,record['target_positions'].cuda()]
            stats=dict(prompt_id=manifest['prompts'][index]['id'],aux=difference(collected_aux,aux_reference),logits=difference(collected_full,logits_reference),
                       diagnostic_seconds=time.perf_counter()-start,reference_used_for_training=False)
            result['full_teacher_diagnostics'].append(stats);save()
            if not stats['aux']['allclose'] or not stats['logits']['allclose']:
                raise AssertionError('strict full-teacher diagnostic allclose failed; stop without tolerance relaxation or training-data replacement')
            del reference,aux_reference,collected_aux,collected_full,logits_reference
        result['passed']=True;save();print('ALL_FEASIBILITY_GATES_PASS',flush=True)
    except Exception as error:
        result['failure']=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
        save();raise


if __name__=='__main__':main()

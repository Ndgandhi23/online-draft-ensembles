"""GPU collector parity and counterbalanced serving+payload preparation trial."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gc
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys
import time
import traceback
import torch
from transformers import LlamaConfig

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent.parent/'modern_pair'))
from import_official import load_eagle3
from training_interface import load_training_class,align_rope_to_deployed_config,add_adapters,token_ttt
from trace_buffer import VerifiedTrace
from capture_generator import instrument_official
from compact_objective import compact_token_ttt,move_record,dense_validation_logits,validate_compact
from numerical_audit import HookCheckedTrace,hook_instrument,numerical,gradient_difference
from feasibility import alignment,useful
from gpu_trace import GPUVerifiedTrace
from instrument import prepare_gpu_generator,set_collector

TENSOR_KEYS=('tokens','aux','target_positions','probabilities','full_argmax','membership','ordered_target_ids')
ORDERS=('ABC','CBA','BCA','ACB','CAB','BAC','ABC','CBA')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cpu_payload(record):
    return {key:value.detach().cpu().clone() if isinstance(value,torch.Tensor) else value for key,value in record.items() if key!='validation_full_logits'}


class HookedGPU(GPUVerifiedTrace):
    _check=HookCheckedTrace._check
    def __init__(self,*args,raw_hooks,**kwargs):
        super().__init__(*args,**kwargs);self.raw_hooks=raw_hooks;self.hook_checks=[]
    @torch.no_grad()
    def prefill(self,tokens,aux,logits):
        self._check(aux,None,'prefill',None)
        return super().prefill(tokens,aux,logits)
    @torch.no_grad()
    def commit(self,tokens,aux,logits,step=None,accepted_extension=None,token_values=None,raw_indices=None):
        if raw_indices is None:raise ValueError('debug raw indices missing')
        self._check(aux,raw_indices,'committed_tree',step)
        return super().commit(tokens,aux,logits,step,accepted_extension,token_values)


@torch.no_grad()
def full_payload(server,prompt,raw,actual,cap=64):
    P=prompt.shape[1];values=useful(raw,P,cap,server.tokenizer.eos_token_id)
    tokens=raw[:,:P+len(values)].detach().clone();L=tokens.shape[1]
    server.base_model.model.tree_mask=None;server.base_model.model.tree_mode=None
    reference=server.base_model(tokens,output_hidden_states=True,use_cache=False)
    aux=torch.cat(reference.hidden_states[:3],-1).detach()
    positions=torch.arange(P-1,L-1,device=tokens.device)
    known=reference.logits[:,positions]
    labels=known.argmax(-1)
    record=dict(tokens=tokens,aux=aux,target_positions=positions,
        probabilities=known.index_select(-1,actual).float().softmax(-1),full_argmax=labels,
        membership=server.eagle_layer.t2d[labels],ordered_target_ids=actual,prompt_length=P,
        useful_cap=cap,stop_reason='eos' if values and values[-1]==server.tokenizer.eos_token_id else 'cap')
    record['compact_tensor_bytes']=sum(value.numel()*value.element_size() for value in record.values() if isinstance(value,torch.Tensor))
    return record,reference.logits.detach()


def relative_gate(captured,reference,P):
    stats=[]
    for index,(a,b) in enumerate(zip(captured.split(2048,-1),reference.split(2048,-1))):
        info=numerical(a,b,P);info['raw_decoder_layer']=(1,13,24)[index]
        info['revised_pass']=info['relative_l2']<1e-5 and info['maximum_per_token_relative_l2']<1e-4
        stats.append(info)
    return stats


def require_tensor_parity(first,second,include_full=False):
    keys=TENSOR_KEYS+(('validation_full_logits',) if include_full else ())
    parity={key:torch.equal(first[key].detach().cpu(),second[key].detach().cpu()) for key in keys}
    if not all(parity.values()):raise AssertionError('CPU/GPU compact tensor parity failed: '+str(parity))
    if first['compact_tensor_bytes']!=second['compact_tensor_bytes']:raise AssertionError('logical compact byte count differs')
    return parity


def add_raw_hooks(server):
    raw={};handles=[]
    for index in (1,13,24):
        def hook(module,inputs,out,index=index):raw[index]=(out[0] if isinstance(out,tuple) else out).detach().clone()
        handles.append(server.base_model.model.layers[index].register_forward_hook(hook))
    return raw,handles


def gradient_validation(server,records,references,manifest,result,save):
    source=manifest['source_path'];draft=next(x['local_dir'] for x in manifest['models'] if x['role']=='draft')
    target_storages={p.untyped_storage().data_ptr() for p in server.base_model.parameters()}
    summaries=[]
    for mode in ('lora','full'):
        cls=load_training_class(source);learner=cls(LlamaConfig.from_pretrained(draft)).cuda().float().eval()
        learner.load_state_dict(server.eagle_layer.state_dict(),strict=True)
        rope=align_rope_to_deployed_config(learner)
        adapters=add_adapters(learner,rank=8) if mode=='lora' else None
        if mode=='full':
            for parameter in learner.parameters():parameter.requires_grad_(True)
            for parameter in learner.embed_tokens.parameters():parameter.requires_grad_(False)
        named=[(name,p) for name,p in learner.named_parameters() if p.requires_grad];params=[p for _,p in named]
        count=sum(p.numel() for p in params)
        if mode=='full' and count!=136847360:raise AssertionError('FULL draft parameter definition changed')
        if any(p.untyped_storage().data_ptr() in target_storages for p in params):raise AssertionError('trainable underlying storage aliases target')
        initial={} if adapters is None else {name:layer.B.detach().clone() for name,layer in adapters.items()}
        for index,(record,reference) in enumerate(zip(records,references)):
            dense=dense_validation_logits(record,len(server.eagle_layer.t2d),'cuda')
            states=('checkpoint_zero_B','diagnostic_nonzero_B') if mode=='lora' else ('checkpoint_full',)
            for state in states:
                if adapters is not None:
                    with torch.no_grad():
                        generator=torch.Generator().manual_seed(171)
                        for name,layer in adapters.items():layer.B.copy_(initial[name] if state=='checkpoint_zero_B' else torch.randn(layer.B.shape,generator=generator).to(layer.B.device)*1e-4)
                a,ainfo=token_ttt(learner,record['aux'],record['tokens'],dense,record['prompt_length'],3)
                ga=torch.autograd.grad(a,params)
                b,binfo=compact_token_ttt(learner,record,3)
                gb=torch.autograd.grad(b,params)
                exact=torch.equal(a,b) and all(torch.equal(x,y) for x,y in zip(ga,gb))
                if not exact:raise AssertionError('same-capture compact/dense loss or ALL '+mode+' gradients not bitwise')
                ref,refinfo=token_ttt(learner,reference['aux'],record['tokens'],reference['logits'],record['prompt_length'],3)
                gr=torch.autograd.grad(ref,params)
                effects=[dict(name=name,**gradient_difference(x,y)) for (name,_),x,y in zip(named,ga,gr)]
                relative_loss=float((a-ref).abs().detach()/ref.detach().abs())
                gradient_gate=all((x['relative_l2'] is not None and x['relative_l2']<1e-4) if x['reference_norm'] else x['max_absolute']<1e-6 for x in effects)
                summary=dict(mode=mode,prompt_id=manifest['prompts'][index]['id'],state=state,trainable_parameters=count,
                    underlying_target_storage_alias=False,rope=rope,same_capture_loss_and_all_gradients_bitwise=True,
                    loss_capture=float(a.detach()),loss_reference=float(ref.detach()),loss_relative_error=relative_loss,
                    reference_effect_pass=relative_loss<1e-4 and gradient_gate,parameters=effects,
                    compact_info=binfo,dense_info=ainfo,reference_info=refinfo)
                summaries.append(summary);result['gradient_validation']=summaries;save()
                if not summary['reference_effect_pass']:raise AssertionError('approved reference loss/gradient effect gate failed')
                del a,b,ref,ga,gb,gr
            del dense
        if adapters is not None:
            with torch.no_grad():
                for name,layer in adapters.items():layer.B.copy_(initial[name])
        del learner,named,params,initial,adapters
        gc.collect();torch.cuda.empty_cache()
        print('GRADIENT_PARITY_AND_REVISED_GATE_PASS',mode,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    if args.output_dir.exists():raise ValueError('fresh trial output required')
    manifest=json.loads(args.manifest.read_text())
    for filename,expected in manifest['local_source_sha256'].items():
        if sha(filename)!=expected:raise ValueError('frozen source changed: '+filename)
    args.output_dir.mkdir(parents=True)
    result=dict(completed=False,optimizer_steps=0,efficacy_trial=False,manifest_sha256=sha(args.manifest),
                original_v1_failed_gate_preserved=True,prevalidation=[],gradient_validation=[],warmups=[],measurements=[])
    output=args.output_dir/'results.json'
    def save():output.write_text(json.dumps(result,indent=2))
    try:
        torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(0)
        source=manifest['source_path'];paths={x['role']:x['local_dir'] for x in manifest['models']};start=time.perf_counter()
        server=load_eagle3(source).from_pretrained(base_model_path=paths['target'],eagle_model_path=paths['draft'],torch_dtype=torch.float32,device_map={'':0},local_files_only=True,**manifest['tree']).eval()
        for p in server.base_model.parameters():p.requires_grad_(False)
        torch.cuda.synchronize();result['model_loading_seconds']=time.perf_counter()-start;result['gpu']=torch.cuda.get_device_name()
        actual=torch.arange(32000,device='cuda')+server.eagle_layer.d2t
        if not torch.equal(actual,server.eagle_layer.t2d.nonzero().flatten()):raise AssertionError('mapping order changed')
        records=[];references=[];prompts=[];raw_gold=[];cpu_gold=[];full_gold=[]
        for prompt in manifest['prompts']:
            text=server.tokenizer.apply_chat_template(prompt['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=server.tokenizer(text,return_tensors='pt',add_special_tokens=False).input_ids.cuda();prompts.append(ids)
            official=server.eagle_generate(ids,max_new_tokens=63,max_length=512,log=True);raw_gold.append(official[0].detach().cpu().clone())
            raw,handles=add_raw_hooks(server)
            cpu=HookCheckedTrace(actual,len(server.eagle_layer.t2d),server.tokenizer.eos_token_id,64,True,raw_hooks=raw)
            cpu_fn,_=hook_instrument(server,cpu,args.output_dir/'validation'/prompt['id']/'cpu')
            cpu_output=cpu_fn(ids,max_new_tokens=63,max_length=512,log=True)
            for handle in handles:handle.remove()
            cpu_record=cpu.finalize()
            raw,handles=add_raw_hooks(server)
            gpu=HookedGPU(actual,server.eagle_layer.t2d,server.tokenizer.eos_token_id,64,True,raw_hooks=raw)
            gpu_fn,_=prepare_gpu_generator(server,gpu,args.output_dir/'validation'/prompt['id']/'gpu',audit_hooks=True)
            gpu_output=gpu_fn(ids,max_new_tokens=63,max_length=512,log=True)
            for handle in handles:handle.remove()
            record=gpu.finalize()
            if not torch.equal(official[0],cpu_output[0]) or not torch.equal(official[0],gpu_output[0]):raise AssertionError('collector changed official raw output')
            parity=require_tensor_parity(cpu_record,record,True)
            alignment(cpu_record,3);validate_compact(record,server.eagle_layer.t2d)
            reference,reference_logits=full_payload(server,ids,official[0],actual)
            layers=relative_gate(record['aux'],reference['aux'],ids.shape[1])
            if not all(x['revised_pass'] for x in layers):raise AssertionError('approved auxiliary relative-error gate failed')
            ref_known=reference_logits[:,record['target_positions']]
            logit_stats=numerical(record['validation_full_logits'],ref_known,ids.shape[1]-1)
            if not logit_stats['old_allclose']:raise AssertionError('original teacher-logit tolerance failed')
            if not torch.equal(record['full_argmax'],reference['full_argmax']) or not torch.equal(record['membership'],reference['membership']):raise AssertionError('reference labels/membership differ')
            pre=dict(prompt_id=prompt['id'],official_raw_output_exact=True,cpu_gpu_tensor_parity=parity,logical_bytes_exact=True,
                     compact_tensor_bytes=record['compact_tensor_bytes'],all_raw_hooks_bitwise=True,
                     raw_hook_checks=cpu.hook_checks+gpu.hook_checks,per_layer=layers,full_teacher_logits=logit_stats,
                     labels_and_oov_membership_exact=True)
            result['prevalidation'].append(pre);save()
            records.append(record);references.append(dict(aux=reference['aux'],logits=reference_logits))
            cpu_gold.append(cpu_payload(cpu_record));full_gold.append(cpu_payload(reference))
            print('GPU_CPU_PARITY_AND_REVISED_NUMERICS_PASS',prompt['id'],flush=True)
            del official,cpu_output,gpu_output,cpu_fn,gpu_fn,cpu,gpu,cpu_record,reference
        gradient_validation(server,records,references,manifest,result,save)
        del records,references,record,reference_logits,ref_known,raw,handles,layers
        gc.collect();torch.cuda.empty_cache()
        # Instrumentation is one-time setup, not per-request payload preparation.
        dummy_cpu=VerifiedTrace(actual,len(server.eagle_layer.t2d),server.tokenizer.eos_token_id,64,False)
        cpu_fn,_=instrument_official(server,dummy_cpu,args.output_dir/'production_generators/cpu')
        dummy_gpu=GPUVerifiedTrace(actual,server.eagle_layer.t2d,server.tokenizer.eos_token_id,64,False)
        gpu_fn,_=prepare_gpu_generator(server,dummy_gpu,args.output_dir/'production_generators/gpu')
        del dummy_cpu,dummy_gpu
        forwards={'count':0}
        def count_target(*unused):forwards['count']+=1
        counter=server.base_model.model.register_forward_pre_hook(count_target)
        def execute(method,ids):
            if method=='A':
                raw=server.eagle_generate(ids,max_new_tokens=63,max_length=512,log=True)
                record,_=full_payload(server,ids,raw[0],actual)
            elif method=='B':
                collector=VerifiedTrace(actual,len(server.eagle_layer.t2d),server.tokenizer.eos_token_id,64,False)
                set_collector(cpu_fn,collector)
                raw=cpu_fn(ids,max_new_tokens=63,max_length=512,log=True)
                record=move_record(collector.finalize(),'cuda')
            else:
                collector=GPUVerifiedTrace(actual,server.eagle_layer.t2d,server.tokenizer.eos_token_id,64,False)
                set_collector(gpu_fn,collector)
                raw=gpu_fn(ids,max_new_tokens=63,max_length=512,log=True)
                record=collector.finalize()
            return raw,record
        def measure(method,index,phase,repeat,position):
            ids=prompts[index]
            forwards['count']=0;torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            raw,record=execute(method,ids)
            torch.cuda.synchronize();seconds=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated();calls=forwards['count']
            if not torch.equal(raw[0].cpu(),raw_gold[index]):raise AssertionError('timed output changed')
            validate_compact(record,server.eagle_layer.t2d)
            require_tensor_parity(record,full_gold[index] if method=='A' else cpu_gold[index],False)
            expected=1+len(raw[3])+(1 if method=='A' else 0)
            if calls!=expected:raise AssertionError('unexpected timed target-forward count')
            P=record['prompt_length'];L=record['tokens'].shape[1];N=L-P;D=record['probabilities'].shape[-1];H=record['aux'].shape[-1]
            # Logical payload transfers; tiny upstream token/EOS metadata excluded.
            d2h=(L*8+L*H*4+N*D*4+N*8+D*8) if method=='B' else 0
            row=dict(prompt_id=manifest['prompts'][index]['id'],phase=phase,repeat=repeat,order_position=position,method=method,
                     end_to_end_seconds=seconds,peak_gpu_allocated_bytes=peak,target_forwards=calls,verification_cycles=len(raw[3]),
                     useful_tokens=N,compact_tensor_bytes=record['compact_tensor_bytes'],bulk_device_to_host_logical_bytes=d2h,
                     bulk_host_to_device_logical_bytes=record['compact_tensor_bytes'] if method=='B' else 0,
                     outputs_and_learning_payload_exact=True,debug_full_logit_retention=False,
                     boundary='Includes collector construction/binding, generation, finalization/conditional normalization, extra teacher for A, H2D for B; excludes validation, code instrumentation and common tokenization.')
            del raw,record
            if method=='B':set_collector(cpu_fn,None)
            if method=='C':set_collector(gpu_fn,None)
            return row
        for index,prompt in enumerate(manifest['prompts']):
            for repeat,order in enumerate(('ABC','CBA')):
                for position,method in enumerate(order):result['warmups'].append(measure(method,index,'warmup',repeat,position))
            for repeat,order in enumerate(ORDERS):
                for position,method in enumerate(order):
                    row=measure(method,index,'measured',repeat,position);result['measurements'].append(row);save()
                print('PAIRED_PREPARATION_REPEAT',prompt['id'],repeat,order,flush=True)
        counter.remove()
        summary=[]
        for prompt in manifest['prompts']:
            measured=[row for row in result['measurements'] if row['prompt_id']==prompt['id']]
            methods={method:[row['end_to_end_seconds'] for row in measured if row['method']==method] for method in 'ABC'}
            pairs=[]
            for repeat in range(8):
                times={row['method']:row['end_to_end_seconds'] for row in measured if row['repeat']==repeat}
                pairs.append(dict(repeat=repeat,C_over_A=times['C']/times['A'],C_over_B=times['C']/times['B']))
            summary.append(dict(prompt_id=prompt['id'],method_median_seconds={method:statistics.median(values) for method,values in methods.items()},
                paired_ratios=pairs,median_paired_C_over_A=statistics.median(x['C_over_A'] for x in pairs),median_paired_C_over_B=statistics.median(x['C_over_B'] for x in pairs)))
        result['summary']=summary;result['completed']=True
        result['interpretation']='Engineering two-probe preparation costs only; no optimizer updates, adaptation efficacy or general live-throughput claim. Old failed gate preserved; revised gate explicitly approved before trial.'
        save();print('GPU_RESIDENT_COST_TRIAL_COMPLETE',flush=True)
    except Exception as error:
        result['failure']=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc());save();raise


if __name__=='__main__':main()

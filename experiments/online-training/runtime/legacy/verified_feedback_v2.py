"""Version2 budgeted verified-feedback selection; normal reusable KV cache setup.

Selection receives only completed-request integer feedback, never correctness
references or teacher labels. All adaptive paths capture/materialize every trace.
"""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,gc,hashlib,json,sys,time
from dataclasses import asdict
from pathlib import Path
from feedback_selector import Feedback,FeedbackSelector,VerificationCounter,unique_tensor_storage_bytes
ROOT=Path(__file__).resolve().parent
ARMS=['frozen','every1','latest','hard']
PHASES=['input_preparation_seconds','serving_seconds','batch_materialization_seconds','buffer_bookkeeping_seconds','update_seconds','deployment_seconds','checkpoint_seconds']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parameter_fingerprint(module):
    """Full named-parameter bytes, diagnostics only; KV buffers intentionally excluded."""
    import torch
    h=hashlib.sha256();payload=0
    for name,parameter in module.named_parameters():
        cpu=parameter.detach().to('cpu').contiguous().reshape(-1).view(torch.uint8)
        h.update((name+'|'+str(tuple(parameter.shape))+'|'+str(parameter.dtype)).encode())
        h.update(memoryview(cpu.numpy()));payload+=parameter.numel()*parameter.element_size()
    return h.hexdigest(),payload


def prepare(a):
    locked=json.loads(a.prompts.read_text());prompts=locked['prompts'][:4] if a.smoke else locked['prompts']
    if len(locked['prompts'])!=128 or len({r['prompt_sha256'] for r in locked['prompts']})!=128:raise ValueError('need locked128unique prompts')
    sources=[Path(__file__),ROOT/'feedback_selector.py',ROOT/'feedback_manifest.py',ROOT/'trace_eagle.py',ROOT/'adapter_export.py',ROOT/'live_eval.py',ROOT/'rollout.py']
    manifest=dict(kind='four-request all-arm smoke' if a.smoke else '128-request counterbalanced verified-feedback development pilot',
        prereg_sha256=digest(ROOT/'verified_feedback/DESIGN.md'),prompt_file=str(a.prompts),prompt_file_sha256=digest(a.prompts),prompts=prompts,warmup_prompts=locked['warmup_prompts'],
        tokens=64,rank=8,horizon=3,lr=3e-4,learner_seed=0,replicas=[dict(seed=0,arms=ARMS)] if a.smoke else [dict(seed=0,arms=ARMS),dict(seed=0,arms=list(reversed(ARMS)))],
        block_size=4,score='Fraction(useful committed response tokens,actual tree verification calls); roots included in numerator; cap/EOS trims numerator,never calls; earliest request breaks exact ties',
        optimizer='persistent AdamW .9/.95 wd0 clip.5; one B1 step on selected completed request',
        warmup='Same4disposable real prompts,trace+oneupdate each for EVERYarm inclfrozen dummy; warmcheckpoint; restoreinitial A/B andnewAdam before scoredstream',
        checkpoints='one common end checkpoint per adaptive arm; warm serialization separately discarded/excluded',
        dtype='fp32 target/draft/features/training',upstream_commit='4a9cf3a1f6cd4a294e6d30a4e7c77cba246d7ca5',
        source_sha256={p.name:digest(p) for p in sources},
        reference_policy='serial target greedy ONCE per132unique prompt,private diagnostics cache; never supplied to selector/trainer',
        primary='total useful tokens / (adaptive setup+initial deployment+sum7mandatoryphase times); capture already in serving; final checkpoint charged',
        promotion='hard full-method throughput>=1.02*frozen AND>=1.02*latest in BOTH same-seed timing replicas,allcorrectness/reproductiongates pass; elseclose/tradeoff',
        data_status='development only; two timing repeats of identical data/initialization,NOTtwoindependentdata seeds')
    a.manifest.parent.mkdir(parents=True,exist_ok=True)
    with a.manifest.open('x') as f:json.dump(manifest,f,indent=2)
    print(a.manifest)


class DiagnosticReferences:
    """Private validation-only token cache; no features and no training-facing getter."""
    def __init__(self):self.__expected={}
    def prepare(self,server,prompts,limit,sync,progress):
        import torch
        from live_eval import target_greedy,useful_tokens
        rows=[];start=time.perf_counter()
        for index,p in enumerate(prompts):
            ids=torch.tensor([p['prompt_tokens']],device='cuda:0');sync();t=time.perf_counter()
            out=target_greedy(server,ids,limit);sync()
            expected=tuple(useful_tokens(out,ids.shape[1],limit,server.tokenizer.eos_token_id))
            self.__expected[p['id']]=expected
            rows.append(dict(prompt_id=p['id'],tokens=list(expected),seconds=time.perf_counter()-t))
            if index%8==0:progress(index,len(prompts))
        return dict(seconds=time.perf_counter()-start,rows=rows)
    def check(self,prompt_id,observed):
        if tuple(observed)!=self.__expected[prompt_id]:raise AssertionError('actual greedy output mismatch: '+prompt_id)


def run(a):
    import torch
    import torch.nn.functional as F
    from adapter_export import export_state,LINEARS
    from trace_eagle import build_collector
    from live_eval import useful_tokens
    from rollout import unroll,objective
    if a.output.exists():raise ValueError('fresh output directory required')
    m=json.loads(a.manifest.read_text())
    for name,h in m['source_sha256'].items():
        if digest(ROOT/name)!=h:raise ValueError('source changed '+name)
    if digest(m['prompt_file'])!=m['prompt_file_sha256']:raise ValueError('locked prompts changed')
    if digest(ROOT/'verified_feedback/DESIGN.md')!=m['prereg_sha256']:raise ValueError('preregistration changed')
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.manual_seed(0)
    sys.path[:0]=[str(a.upstream),str(ROOT.parent/'MoEficationSetUp/code')]
    from eagle.model.ea_model import EaModel
    from eagle.model.kv_cache import initialize_past_key_values
    import e3_views as e3
    from e11_lora import LoraHead
    a.output.mkdir(parents=True);(a.output/'manifest.json').write_text(a.manifest.read_text())
    result=dict(manifest=m,passed=False,correctness_passed=True,replicas=[],failures=[],trajectory_mismatches=[])
    def save():(a.output/'results.json').write_text(json.dumps(result,indent=2))
    def sync():
        for dev in [0,1]:torch.cuda.synchronize(dev)
    def encode(p):return torch.tensor([p['prompt_tokens']],device='cuda:0')
    cache=ROOT.parent/'MoEficationSetUp/cache';mapping={'model.embed_tokens':0,'model.norm':1,'lm_head':0}
    mapping.update({'model.layers.'+str(i):0 if i<16 else 1 for i in range(32)})
    start=time.perf_counter()
    server=EaModel.from_pretrained(base_model_path=str(cache/'vicuna'),ea_model_path=str(cache/'eagle_head'),torch_dtype=torch.float32,device_map=mapping,local_files_only=True).eval()
    for p in server.parameters():p.requires_grad_(False)
    # Reference helper is inference_mode-decorated. Allocate mutable reusable KV
    # buffers beforehand as NORMAL tensors so official no_grad decoding can zero them.
    with torch.inference_mode(False),torch.no_grad():
        server.past_key_values,server.past_key_values_data,server.current_length_data=initialize_past_key_values(server.base_model)
    if server.current_length_data.is_inference() or any(t.is_inference() for t in server.past_key_values_data):raise AssertionError('reusable KV cache must be normal tensors')
    public=e3.load_sd();checkpoint=torch.load(cache/'ckpt/e9_T1_12k.pt',map_location='cpu',weights_only=True)
    server.ea_layer.load_state_dict(export_state(public,checkpoint),strict=True)
    collect=build_collector(a.upstream,a.output/'capture_only.diff');sync()
    result['common_loading_seconds']=time.perf_counter()-start
    start=time.perf_counter();teacher_reference=server.base_model.lm_head.weight.detach().clone();sync()
    result['diagnostic_teacher_snapshot_seconds']=time.perf_counter()-start
    sync();start=time.perf_counter();target_fingerprint,target_payload=parameter_fingerprint(server.base_model);sync()
    result['target_parameter_initial_sha256']=target_fingerprint;result['target_parameter_payload_bytes']=target_payload
    result['diagnostic_initial_target_fingerprint_seconds']=time.perf_counter()-start
    diagnostics=DiagnosticReferences();save()
    result['reference_precompute']=diagnostics.prepare(server,m['prompts']+m['warmup_prompts'],m['tokens'],sync,lambda i,n:print('REFERENCE',i,n,flush=True));save()
    def make_trainer(seed):
        torch.manual_seed(seed)
        head=e3.Head(public,1).to('cuda:1').float().eval();head.load_state_dict(checkpoint,strict=False)
        lh=LoraHead(head,r=m['rank'],K=1,seed=seed);lh.set_active(0)
        opt=torch.optim.AdamW(lh.params(0),lr=m['lr'],betas=(.9,.95),weight_decay=0)
        lm=server.base_model.lm_head.weight.detach().to('cuda:1').clone()
        return lh,opt,lm
    def fresh_optimizer(lh):return torch.optim.AdamW(lh.params(0),lr=m['lr'],betas=(.9,.95),weight_decay=0)
    def state_hash(state):return hashlib.sha256(b''.join(state[k].numpy().tobytes() for k in sorted(state))).hexdigest()
    def deploy(lh,adapted):
        trunk={n+'.weight':lh.lins[n].base.weight for n in LINEARS};trunk.update({'fc.bias':lh.lins['fc'].base.bias,'norm_w':lh.head.norm_w})
        lora={n+'.'+ab:getattr(layer,ab)[0] for n,layer in lh.lins.items() for ab in 'AB'} if adapted else None
        with torch.no_grad():server.ea_layer.load_state_dict(export_state(server.ea_layer.state_dict(),trunk,lora),strict=True);server.ea_layer.reset_kv()
    def validate_labels(batch,tokens,lm):
        with torch.no_grad():
            labels=F.linear(batch['tgt'][batch['mask']],lm).argmax(-1)
            positions=batch['mask'][0].nonzero().flatten();actual=tokens[0,positions.to(tokens.device)+2].to(labels.device)
            if not torch.equal(labels,actual):raise AssertionError('verified features do not label actual response')
    def update(lh,opt,batch,lm):
        sync();start=time.perf_counter();opt.zero_grad(set_to_none=True)
        outputs=unroll(lh.head,batch,m['horizon'],noise=False)
        loss,_=objective(outputs,batch['tgt'],lm,batch['mask'],valid=torch.ones_like(batch['mask']),mode='uniform')
        loss.backward();gn=torch.nn.utils.clip_grad_norm_(lh.params(0),.5)
        if not torch.isfinite(gn):raise FloatingPointError('nonfinite gradient')
        opt.step();sync()
        return dict(seconds=time.perf_counter()-start,loss=float(loss.detach()),gradient_norm=float(gn))
    def checkpoint_state(lh,opt,path):
        state=dict(lora=lh.get_state(0),optimizer=opt.state_dict());gpu_payload=unique_tensor_storage_bytes(opt.state_dict())
        torch.save(state,path);sync()
        return dict(path=str(path),file_bytes=path.stat().st_size,lora_cpu_payload_bytes=unique_tensor_storage_bytes(state['lora']),optimizer_tensor_payload_bytes=gpu_payload)
    arm_now=None;request_now=None;replica_now=None;row=None
    try:
      for ri,replica in enumerate(m['replicas']):
        replica_now=ri;rep=dict(index=ri,seed=replica['seed'],arms=[]);result['replicas'].append(rep)
        for arm in replica['arms']:
          arm_now=arm;adaptive=arm!='frozen';sync();start=time.perf_counter();lh,opt,lm=make_trainer(replica['seed']);sync();trainer_setup=time.perf_counter()-start
          initial=lh.get_state(0);initial_hash=state_hash(initial)
          teacher_storages={(str(p.device),p.untyped_storage().data_ptr()) for p in server.base_model.parameters()}
          if any((str(p.device),p.untyped_storage().data_ptr()) in teacher_storages for p in lh.params(0)):raise AssertionError('learner aliases teacher parameter storage')
          if any(p.requires_grad for p in server.base_model.parameters()):raise AssertionError('target parameter unexpectedly trainable')
          # Identical disposable warmup for all policies, including frozen benchmark dummy.
          sync();warm_start=time.perf_counter();deploy(lh,False)
          warm_calls=[]
          for wp in m['warmup_prompts']:
            ids=encode(wp)
            with VerificationCounter(server) as vc:tr=collect(server,ids,max_new_tokens=m['tokens']-1)
            useful=tr.useful_prefix(ids.shape[1],m['tokens'],server.tokenizer.eos_token_id)
            diagnostics.check(wp['id'],useful.tokens[0,ids.shape[1]:].tolist())
            batch=useful.training_batch(ids.shape[1]);validate_labels(batch,useful.tokens,lm)
            update(lh,opt,batch,lm);deploy(lh,True);warm_calls.append(vc.calls)
            del tr,useful,batch
          warm_io=checkpoint_state(lh,opt,a.output/f'warmup_disposable_rep{ri}_{arm}.pt')
          lh.load_state(0,initial);opt=fresh_optimizer(lh)
          assert state_hash(lh.get_state(0))==initial_hash and len(opt.state)==0
          sync();warm_seconds=time.perf_counter()-warm_start
          sync();start=time.perf_counter();deploy(lh,False);sync();initial_deploy=time.perf_counter()-start
          ar=dict(arm=arm,initial_lora_sha256=initial_hash,optimizer_fresh=True,adaptive_setup_seconds=trainer_setup if adaptive else 0.,
              excluded_frozen_dummy_setup_seconds=trainer_setup if not adaptive else 0.,excluded_warmup_seconds=warm_seconds,
              warmup_calls=warm_calls,warmup_checkpoint=warm_io,initial_deployment_seconds=initial_deploy,rows=[],selected_requests=[])
          rep['arms'].append(ar);save()
          if not adaptive:
              del lh,opt,lm;gc.collect();torch.cuda.empty_cache();lh=opt=lm=None
          selector=FeedbackSelector(arm) if adaptive else None;buffer={};updates=0
          for dev in [0,1]:torch.cuda.reset_peak_memory_stats(dev)
          for i,prompt in enumerate(m['prompts']):
            request_now=i;row=dict(request=i,prompt_id=prompt['id'],served_version=updates if adaptive else 0,
                **{k:0.0 for k in PHASES});allstart=time.perf_counter()
            sync();start=time.perf_counter();ids=encode(prompt);sync();row['input_preparation_seconds']=time.perf_counter()-start;P=ids.shape[1]
            sync();start=time.perf_counter()
            with VerificationCounter(server) as counter:
                trace=collect(server,ids,max_new_tokens=m['tokens']-1) if adaptive else None
                generated=trace.tokens if adaptive else server.eagenerate(ids,max_new_tokens=m['tokens']-1)
            generated_ids=useful_tokens(generated,P,m['tokens'],server.tokenizer.eos_token_id);sync();row['serving_seconds']=time.perf_counter()-start
            if counter.calls<1 or (adaptive and counter.calls!=len(trace.cycles)):raise AssertionError('verification-call accounting mismatch')
            row.update(useful_tokens=len(generated_ids),raw_generated_tokens=generated.shape[1]-P,verification_calls=counter.calls,
                feedback_score_numerator=len(generated_ids),feedback_score_denominator=counter.calls,feedback_score=float(Feedback(i,prompt['id'],len(generated_ids),counter.calls).score),
                token_ids=generated_ids,prompt_tokens=P,host_feature_transfer_bytes=0,host_input_token_payload_bytes=ids.numel()*ids.element_size(),
                host_output_token_payload_bytes=(generated.shape[1]-P)*generated.element_size())
            start=time.perf_counter();diagnostics.check(prompt['id'],generated_ids);row['diagnostic_output_check_seconds']=time.perf_counter()-start
            if adaptive:
                sync();start=time.perf_counter();useful=trace.useful_prefix(P,m['tokens'],server.tokenizer.eos_token_id);batch=useful.training_batch(P);sync();row['batch_materialization_seconds']=time.perf_counter()-start
                row.update(capture_host_seconds=trace.capture_host_seconds,capture_cuda_event_ms=trace.capture_cuda_ms,
                    cross_device_token_payload_bytes=batch['nxt'].numel()*batch['nxt'].element_size(),device_feature_clone_payload_bytes=useful.hidden.numel()*useful.hidden.element_size(),
                    collector_host_index_payload_bytes=sum(c['emitted_tokens']*8+16 for c in trace.cycles),
                    host_useful_cap_token_payload_bytes=min(m['tokens'],trace.tokens.shape[1]-P)*trace.tokens.element_size(),
                    all_required_positions_available=bool(useful.available[:,:-1].all()),zero_extension_cycles=sum(c['accepted_draft_tokens']==0 for c in trace.cycles))
                sync();start=time.perf_counter();validate_labels(batch,useful.tokens,lm);sync();row['diagnostic_label_seconds']=time.perf_counter()-start;row['labels_exact']=True
                if i in [0,len(m['prompts'])-1]:
                    sync();start=time.perf_counter()
                    with torch.no_grad():
                        pred=lh.head(batch['nxt'],[batch['feats']['final']]);server.ea_layer.tree_mask=None
                        official=server.ea_layer(batch['feats']['final'],batch['nxt'],use_cache=False)
                        torch.testing.assert_close(pred,official,rtol=2e-4,atol=2e-4)
                    sync();row['diagnostic_head_parity_seconds']=time.perf_counter()-start;del pred,official
                sync();start=time.perf_counter();buffer[i]=batch
                feedback=Feedback(i,prompt['id'],len(generated_ids),counter.calls,completed=True);selected=selector.observe(feedback)
                row['block_feedback']=[dict(asdict(f),score_fraction=str(f.score)) for f in selector.pending]
                row['buffer_records_before_update']=len(buffer);row['buffer_storage_bytes_before_update']=unique_tensor_storage_bytes(buffer)
                row['selected_request']=selected.request if selected else None;row['selected_prompt_id']=selected.prompt_id if selected else None
                row['buffer_bookkeeping_seconds']+=time.perf_counter()-start
                del batch,useful,trace
                if selected is not None:
                    selected_batch=buffer[selected.request];metrics=update(lh,opt,selected_batch,lm);row['update_seconds']=metrics.pop('seconds');row.update(metrics);updates+=1
                    sync();start=time.perf_counter();deploy(lh,True);sync();row['deployment_seconds']=time.perf_counter()-start
                    start=time.perf_counter();selector.commit_update(selected);buffer.clear();del selected_batch;row['buffer_bookkeeping_seconds']+=time.perf_counter()-start
                    ar['selected_requests'].append(dict(after_request=i,selected_request=selected.request,prompt_id=selected.prompt_id,score_fraction=str(selected.score)))
                row['buffer_records_after_update']=len(buffer);row['buffer_storage_bytes_after_update']=unique_tensor_storage_bytes(buffer)
                row['optimizer_updates_completed']=updates
                if i+1==len(m['prompts']):
                    if buffer or selector.pending:raise AssertionError('partial block at protocol end')
                    expected=len(m['prompts']) if arm=='every1' else len(m['prompts'])//4
                    if updates!=expected:raise AssertionError('mismatched admitted update count')
                    sync();start=time.perf_counter();row['final_checkpoint']=checkpoint_state(lh,opt,a.output/f'rep{ri}_{arm}_end.pt');row['checkpoint_seconds']=time.perf_counter()-start
            else:del trace
            row['instrumented_gpu_allocated_bytes']=[torch.cuda.memory_allocated(dev) for dev in [0,1]]
            row['instrumented_gpu_peak_allocated_bytes']=[torch.cuda.max_memory_allocated(dev) for dev in [0,1]]
            sync();start=time.perf_counter()
            if not torch.equal(server.base_model.lm_head.weight,teacher_reference):raise AssertionError('target LM changed')
            sync();row['diagnostic_target_immutable_seconds']=time.perf_counter()-start
            row['method_seconds']=sum(row[k] for k in PHASES);row['fully_instrumented_seconds']=time.perf_counter()-allstart
            if ri>0:
                prior=next(x for x in result['replicas'][0]['arms'] if x['arm']==arm)['rows'][i]
                if row['verification_calls']!=prior['verification_calls'] or row.get('selected_request')!=prior.get('selected_request'):
                    mismatch=dict(arm=arm,request=i,previous_calls=prior['verification_calls'],calls=row['verification_calls'],previous_selected=prior.get('selected_request'),selected=row.get('selected_request'))
                    result['trajectory_mismatches'].append(mismatch);print('TRAJECTORY_MISMATCH',mismatch,flush=True)
            ar['rows'].append(row);save()
            if i%8==0:print('FEEDBACK_REQUEST',ri,arm,i,row['useful_tokens'],counter.calls,'updates',updates,flush=True)
          ar['useful_tokens']=sum(r['useful_tokens'] for r in ar['rows']);ar['method_seconds']=ar['adaptive_setup_seconds']+initial_deploy+sum(r['method_seconds'] for r in ar['rows'])
          ar['tokens_per_second']=ar['useful_tokens']/ar['method_seconds'];ar['updates']=updates
          if adaptive:
              ar['final_lora_sha256']=state_hash(lh.get_state(0));del lh,opt,lm,initial;gc.collect();torch.cuda.empty_cache()
          save();print('FEEDBACK_ARM_COMPLETE',ri,arm,ar['useful_tokens'],ar['method_seconds'],ar['tokens_per_second'],flush=True)
      sync();start=time.perf_counter();end_fingerprint,end_payload=parameter_fingerprint(server.base_model);sync()
      result['target_parameter_final_sha256']=end_fingerprint;result['diagnostic_final_target_fingerprint_seconds']=time.perf_counter()-start
      if end_fingerprint!=target_fingerprint or end_payload!=target_payload:raise AssertionError('target full parameter bytes changed')
      result['passed']=True;result['trajectory_reproduced']=not result['trajectory_mismatches']
      gains=[]
      for rep in result['replicas']:
        arms={x['arm']:x for x in rep['arms']};hard=arms['hard']['tokens_per_second']
        gains.append(dict(replica=rep['index'],hard_vs_frozen=hard/arms['frozen']['tokens_per_second']-1,hard_vs_latest=hard/arms['latest']['tokens_per_second']-1))
      result['promotion_comparisons']=gains
      result['promotion_passed']=len(gains)==2 and result['trajectory_reproduced'] and all(g['hard_vs_frozen']>=.02 and g['hard_vs_latest']>=.02 for g in gains)
      save()
    except Exception as error:
      result['correctness_passed']=False;result['failures'].append(dict(replica=replica_now,arm=arm_now,request=request_now,type=type(error).__name__,message=str(error),partial_row=row));save();raise


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--prepare',action='store_true');ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path)
    ap.add_argument('--prompts',type=Path,default=ROOT/'verified_feedback/locked_prompts_s0.json');ap.add_argument('--upstream',type=Path,default=Path('/tmp/online-eagle-upstream'));a=ap.parse_args()
    if a.prepare:prepare(a)
    else:run(a)


if __name__=='__main__':main()

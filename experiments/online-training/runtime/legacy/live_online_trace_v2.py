"""Version2 within-run frozen/extra-teacher/verified-trace true-online pilot.

Read-only helpers and pinned upstream; no prior runner is modified. No cache of
future completions. Each adaptive request is served before its single update.
"""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,gc,hashlib,json,random,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(a):
    base=json.loads(a.base_manifest.read_text())
    prompts=base['prompts'][:2] if a.smoke else base['prompts']
    if len(base['prompts'])!=32 or base['tokens']!=64:raise ValueError('expected frozen32request64token protocol')
    arms=['frozen','head_extra_teacher','head_verified_trace'];random.Random(20261110).shuffle(arms)
    if not a.smoke:arms.reverse() # preapproved reversal of frozen two-request smoke order
    sources=[Path(__file__),ROOT/'trace_eagle.py',ROOT/'adapter_export.py',ROOT/'live_eval.py',ROOT/'live_online.py',ROOT/'rollout.py']
    m=dict(kind='two-request trace-integration smoke' if a.smoke else '32-request trace-integration development pilot',
        parent_manifest=str(a.base_manifest),parent_manifest_sha256=digest(a.base_manifest),
        prompts=prompts,tokens=64,seed=0,rank=8,lr=3e-4,horizon=3,updates=1,arms=arms,
        order_seed=20261110,arm_order='reverse of seeded smoke permutation for full run; selected before full data; order confounding remains',
        boundary_checkpoints=[2] if a.smoke else [8,24,32],parity_requests=[0,len(prompts)-1],
        source_sha256={p.name:digest(p) for p in sources},upstream_commit=base['upstream_commit'],
        dtype='float32 target/features/training/draft; no autocast',
        costs='primary=inputprep+serve(includingtracecapture)+extra-teacher-onlycollection+materialization/H2D+update+deploy+boundaryIO+initialdeploy+adaptive-onlysetup',
        research='serial target reference,all-requestlabelchecks,first/lastfullhidden+headparity,teacherimmutability,artifact bookkeeping separately recorded; excludedprimary',
        teacher_feature_sources={'head_extra_teacher':'extra completed-sequence full target forward','head_verified_trace':'prefill+selected verified target-tree states only'},
        cap='64useful tokens includingEOS,rawverificationovershootfullytimed;IDs/statesjointlysliced')
    a.manifest.parent.mkdir(parents=True,exist_ok=True)
    with a.manifest.open('x') as f:json.dump(m,f,indent=2)
    print(a.manifest,arms)


def run(a):
    import torch
    import torch.nn.functional as F
    from adapter_export import export_state,LINEARS
    from live_eval import target_greedy,useful_tokens
    from live_online import live_batch
    from trace_eagle import build_collector
    from rollout import unroll,objective
    if a.output.exists():raise ValueError('fresh output directory required')
    m=json.loads(a.manifest.read_text())
    for name,h in m['source_sha256'].items():
        if digest(ROOT/name)!=h:raise ValueError('source changed '+name)
    if digest(m['parent_manifest'])!=m['parent_manifest_sha256']:raise ValueError('parent protocol changed')
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.manual_seed(m['seed'])
    sys.path[:0]=[str(a.upstream),str(ROOT.parent/'MoEficationSetUp/code')]
    from eagle.model.ea_model import EaModel
    from eagle.model.utils import reset_tree_mode
    import e3_views as e3
    from e11_lora import LoraHead
    a.output.mkdir(parents=True);(a.output/'manifest.json').write_text(a.manifest.read_text())
    result=dict(manifest=m,manifest_sha256=digest(a.manifest),passed=False,arms=[],failures=[],
        target_immutable=True,output_equivalence=True,labels_exact=True,trace_hidden_parity=True)
    def save():
        (a.output/'results.json').write_text(json.dumps(result,indent=2))
    def sync():
        for device in [0,1]:torch.cuda.synchronize(device)
    cache=ROOT.parent/'MoEficationSetUp/cache';mapping={'model.embed_tokens':0,'model.norm':1,'lm_head':0}
    mapping.update({'model.layers.'+str(i):0 if i<16 else 1 for i in range(32)})
    start=time.perf_counter()
    server=EaModel.from_pretrained(base_model_path=str(cache/'vicuna'),ea_model_path=str(cache/'eagle_head'),torch_dtype=torch.float32,device_map=mapping,local_files_only=True).eval()
    for p in server.parameters():p.requires_grad_(False)
    public=e3.load_sd();checkpoint=torch.load(cache/'ckpt/e9_T1_12k.pt',map_location='cpu',weights_only=True)
    frozen_eagle=export_state(public,checkpoint)
    server.ea_layer.load_state_dict(frozen_eagle,strict=True)
    collect=build_collector(a.upstream,a.output/'capture_only.diff');sync()
    result['common_loading_seconds']=time.perf_counter()-start
    start=time.perf_counter();teacher_reference=server.base_model.lm_head.weight.detach().clone();sync()
    result['research_validation_setup_seconds']=time.perf_counter()-start
    result['devices']=[torch.cuda.get_device_name(i) for i in [0,1]]
    def encode(p):return torch.tensor([p['prompt_tokens']],device='cuda:0')
    ids=encode(m['prompts'][0]);sync();start=time.perf_counter()
    server.eagenerate(ids,max_new_tokens=m['tokens']-1);target_greedy(server,ids,m['tokens']);sync()
    result['common_excluded_warmup_seconds']=time.perf_counter()-start;save()
    arm_last=None;request_last=None;row=None
    try:
      for arm in m['arms']:
        arm_last=arm;adaptive=arm!='frozen';lh=None;optimizer=None;teacher_lm=None
        adaptive_setup=0.0;learner_init_sha=None;learner_validation_seconds=0.0;optimizer_fresh=None
        if adaptive:
            torch.manual_seed(m['seed']);sync();start=time.perf_counter()
            head=e3.Head(public,1).to('cuda:1').float().eval();head.load_state_dict(checkpoint,strict=False)
            lh=LoraHead(head,r=m['rank'],K=1,seed=m['seed']);lh.set_active(0)
            optimizer=torch.optim.AdamW(lh.params(0),lr=m['lr'],betas=(.9,.95),weight_decay=0)
            teacher_lm=server.base_model.lm_head.weight.detach().to('cuda:1').clone();sync()
            adaptive_setup=time.perf_counter()-start
            sync();validation_start=time.perf_counter();initial_state=lh.get_state(0)
            learner_init_sha=hashlib.sha256(b''.join(initial_state[k].numpy().tobytes() for k in sorted(initial_state))).hexdigest()
            optimizer_fresh=len(optimizer.state)==0
            if not optimizer_fresh:raise AssertionError('optimizer inherited state')
            if 'learner_initial_reference_sha256' in result and result['learner_initial_reference_sha256']!=learner_init_sha:raise AssertionError('adaptive initial parameters differ')
            result['learner_initial_reference_sha256']=learner_init_sha
            sync();learner_validation_seconds=time.perf_counter()-validation_start;del initial_state
        def deploy(adapted):
            with torch.no_grad():
                if lh is None:state=frozen_eagle
                else:
                    trunk={name+'.weight':lh.lins[name].base.weight for name in LINEARS}
                    trunk.update({'fc.bias':lh.lins['fc'].base.bias,'norm_w':lh.head.norm_w})
                    lora={name+'.'+ab:getattr(layer,ab)[0] for name,layer in lh.lins.items() for ab in 'AB'} if adapted else None
                    state=export_state(server.ea_layer.state_dict(),trunk,lora)
                server.ea_layer.load_state_dict(state,strict=True);server.ea_layer.reset_kv()
        sync();start=time.perf_counter();deploy(False);sync();initial_deploy=time.perf_counter()-start
        arm_result=dict(arm=arm,adaptive_setup_seconds=adaptive_setup,initial_deployment_seconds=initial_deploy,
            learner_initial_sha256=learner_init_sha,optimizer_fresh=optimizer_fresh,research_learner_validation_seconds=learner_validation_seconds,rows=[])
        result['arms'].append(arm_result);save()
        for index,prompt in enumerate(m['prompts']):
          request_last=index;row=dict(request=index,prompt_id=prompt['id'],served_version=index if adaptive else 0,
              input_preparation_seconds=0.,serving_seconds=0.,label_collection_seconds=0.,batch_transfer_seconds=0.,
              update_seconds=0.,deployment_seconds=0.,boundary_checkpoint_seconds=0.,diagnostic_reference_seconds=0.,
              diagnostic_label_seconds=0.,diagnostic_hidden_parity_seconds=0.,diagnostic_head_parity_seconds=0.)
          fully_start=time.perf_counter();sync();start=time.perf_counter();ids=encode(prompt);sync();row['input_preparation_seconds']=time.perf_counter()-start;P=ids.shape[1]
          sync();start=time.perf_counter()
          trace=collect(server,ids,max_new_tokens=m['tokens']-1) if arm=='head_verified_trace' else None
          generated=trace.tokens if trace is not None else server.eagenerate(ids,max_new_tokens=m['tokens']-1)
          sync();row['serving_seconds']=time.perf_counter()-start
          generated_ids=useful_tokens(generated,P,m['tokens'],server.tokenizer.eos_token_id)
          row.update(useful_tokens=len(generated_ids),raw_generated_tokens=generated.shape[1]-P,token_ids=generated_ids,prompt_tokens=P)
          # Reference is research only; it never provides training features or labels.
          sync();start=time.perf_counter();reference=target_greedy(server,ids,m['tokens']);sync();row['diagnostic_reference_seconds']=time.perf_counter()-start
          truth=useful_tokens(reference,P,m['tokens'],server.tokenizer.eos_token_id)
          if generated_ids!=truth:
              result['output_equivalence']=False;raise AssertionError('actual greedy output differs from target reference')
          row['output_equal_reference']=True
          if adaptive:
            if trace is not None:
                sync();start=time.perf_counter();useful=trace.useful_prefix(P,m['tokens'],server.tokenizer.eos_token_id);bt=useful.training_batch(P);sync()
                completed=useful.tokens;hidden=useful.hidden;row['batch_transfer_seconds']=time.perf_counter()-start
                row.update(capture_host_seconds=trace.capture_host_seconds,capture_cuda_event_ms=trace.capture_cuda_ms,
                    normalized_trace_positions=hidden.shape[1],verified_feature_bytes=hidden.numel()*hidden.element_size(),
                    zero_extension_cycles=sum(c['accepted_draft_tokens']==0 for c in trace.cycles),verified_cycles=trace.cycles,
                    all_required_positions_available=bool(useful.available[:,:-1].all()))
            else:
                sync();start=time.perf_counter();completed=torch.cat([ids,torch.tensor([generated_ids],device='cuda:0')],-1)
                reset_tree_mode(server)
                with torch.no_grad():hidden=server.base_model.model(input_ids=completed,use_cache=False,output_hidden_states=False).last_hidden_state.detach()
                sync();row['label_collection_seconds']=time.perf_counter()-start
                sync();start=time.perf_counter();bt=live_batch(completed,hidden,P);sync();row['batch_transfer_seconds']=time.perf_counter()-start
            # All-request label check uses arm features; no reference features enter training.
            sync();start=time.perf_counter()
            with torch.no_grad():
                labels=F.linear(bt['tgt'][bt['mask']],teacher_lm).argmax(-1)
                positions=bt['mask'][0].nonzero().flatten();actual=completed[0,positions.to('cuda:0')+2].to(labels.device)
                if not torch.equal(labels,actual):result['labels_exact']=False;raise AssertionError('training labels differ from actual greedy response')
            sync();row['diagnostic_label_seconds']=time.perf_counter()-start;row['label_alignment_exact']=True
            row['response_loss_positions']=int(bt['mask'].sum())
            if index in m['parity_requests']:
                if trace is not None:
                    sync();start=time.perf_counter();reset_tree_mode(server)
                    with torch.no_grad():full=server.base_model.model(input_ids=completed,use_cache=False,output_hidden_states=False).last_hidden_state.detach().to(hidden.device)
                    sync();row['diagnostic_hidden_parity_seconds']=time.perf_counter()-start
                    row['trace_full_target_max_abs']=float((hidden-full).abs().max())
                    try:torch.testing.assert_close(hidden,full,rtol=2e-4,atol=2e-4)
                    except AssertionError:result['trace_hidden_parity']=False;raise
                    del full
                sync();start=time.perf_counter()
                with torch.no_grad():
                    pred=lh.head(bt['nxt'],[bt['feats']['final']]);server.ea_layer.tree_mask=None
                    official=server.ea_layer(bt['feats']['final'],bt['nxt'],use_cache=False)
                    torch.testing.assert_close(pred,official,rtol=2e-4,atol=2e-4)
                sync();row['diagnostic_head_parity_seconds']=time.perf_counter()-start;row['head_export_parity']=True
                del pred,official
            sync();start=time.perf_counter();optimizer.zero_grad(set_to_none=True)
            outputs=unroll(lh.head,bt,m['horizon'],noise=False);loss,_=objective(outputs,bt['tgt'],teacher_lm,bt['mask'],valid=torch.ones_like(bt['mask']),mode='uniform')
            loss.backward();gn=torch.nn.utils.clip_grad_norm_(lh.params(0),.5)
            if not torch.isfinite(gn):raise FloatingPointError('nonfinite update gradient')
            optimizer.step();sync();row['update_seconds']=time.perf_counter()-start;row.update(loss=float(loss.detach()),gradient_norm=float(gn),optimizer_updates=index+1)
            sync();start=time.perf_counter();deploy(True);sync();row['deployment_seconds']=time.perf_counter()-start
            del outputs,loss,bt,hidden,completed
            if trace is not None:del useful
            if index+1 in m['boundary_checkpoints']:
                sync();start=time.perf_counter();path=a.output/f'{arm}_boundary{index+1}.pt'
                torch.save(dict(requests_completed=index+1,lora=lh.get_state(0),optimizer=optimizer.state_dict()),path);sync()
                row['boundary_checkpoint_seconds']=time.perf_counter()-start;row['boundary_checkpoint']=str(path)
          del trace
          sync();start=time.perf_counter()
          if not torch.equal(server.base_model.lm_head.weight,teacher_reference):result['target_immutable']=False;raise AssertionError('target LM changed')
          sync();row['diagnostic_teacher_immutability_seconds']=time.perf_counter()-start
          row['method_seconds']=sum(row[k] for k in ['input_preparation_seconds','serving_seconds','label_collection_seconds','batch_transfer_seconds','update_seconds','deployment_seconds','boundary_checkpoint_seconds'])
          row['fully_instrumented_seconds']=time.perf_counter()-fully_start;arm_result['rows'].append(row);save()
          print('TRACE_ONLINE_REQUEST',arm,index,row['useful_tokens'],flush=True)
        arm_result['useful_tokens']=sum(r['useful_tokens'] for r in arm_result['rows'])
        arm_result['primary_method_seconds']=adaptive_setup+initial_deploy+sum(r['method_seconds'] for r in arm_result['rows'])
        arm_result['primary_tokens_per_second']=arm_result['useful_tokens']/arm_result['primary_method_seconds']
        arm_result['serving_seconds']=sum(r['serving_seconds'] for r in arm_result['rows'])
        arm_result['serving_tokens_per_second']=arm_result['useful_tokens']/arm_result['serving_seconds'];save()
        if adaptive:del head
        del lh,optimizer,teacher_lm;gc.collect();torch.cuda.empty_cache()
      result['passed']=True;save()
    except Exception as error:
      result['failures'].append(dict(arm=arm_last,request=request_last,type=type(error).__name__,message=str(error),partial_row=row));save();raise


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--prepare',action='store_true');ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path)
    ap.add_argument('--base-manifest',type=Path,default=ROOT/'live_online_32_manifest_v2.json')
    ap.add_argument('--upstream',type=Path,default=Path('/tmp/online-eagle-upstream'));a=ap.parse_args()
    if a.prepare:prepare(a)
    else:run(a)


if __name__=='__main__':main()

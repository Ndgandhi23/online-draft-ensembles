"""Fresh-development confirmation worker. See PREREG_FRESH_CONFIRMATION.md."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from optimizer_study import make_stream, digest_file, fresh_optimizer


from loss_study import recipe_loss
from output_study import DraftProjection,run_chain_projected


MANDATORY_COST_FIELDS=('context_preparation_seconds','target_preparation_seconds','frozen_feature_seconds','base_logit_preparation_seconds','backward_seconds','optimizer_seconds','postupdate_materialization_seconds')


def validate_cost_record(row):
    import math
    values=[row[key] for key in MANDATORY_COST_FIELDS]
    if any(not math.isfinite(value) or value<0 for value in values):
        raise ValueError('invalid mandatory update cost')
    if not math.isclose(sum(values),row['mandatory_update_administration_seconds'],rel_tol=1e-10,abs_tol=1e-12):
        raise ValueError('mandatory update cost does not equal persisted components')
    return sum(values)


def return_stream(math,other,requests):
    n=requests//3
    if len(math)<requests-n or len(other)<n:raise ValueError('insufficient cache')
    return math[:n]+other[:n]+math[n:requests-n]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--requests',type=int,default=120)
    ap.add_argument('--locked-plan',type=Path,required=True)
    ap.add_argument('--smoke-requests',type=int,default=None)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--max-length',type=int,default=512)
    ap.add_argument('--starts',type=int,default=32)
    ap.add_argument('--dev-every',type=int,default=40)
    a=ap.parse_args()
    if min(a.requests,a.starts,a.dev_every)<1 or a.output_dir.exists():
        raise ValueError('positive settings and fresh output directory required')
    import torch
    import torch.nn.functional as F
    from rollout import unroll
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'MoEficationSetUp/code'))
    import e3_views as e3
    import e6_sim as sim
    from e11_lora import LoraHead,load_trunk
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no downloads')
    torch.manual_seed(a.seed)
    started=time.perf_counter()
    a.output_dir.mkdir(parents=True)
    plan=json.loads(a.locked_plan.read_text())
    if plan['requests']!=a.requests or plan['starts']!=a.starts:
        raise ValueError('worker settings differ from locked plan')
    assigned=plan['by_seed'][str(a.seed)]
    streams={name:[tuple(item) for item in items] for name,items in assigned['streams'].items()}
    dev={name:[tuple(item) for item in items] for name,items in assigned['dev'].items()}
    devhash=plan.get('dev_prompt_hashes',[])
    def prompt_hash(item):
        m=e3.split(item[0]).meta;i=item[1];off=int(m['off'][i]);P=int(m['P'][i])
        return hashlib.sha256(m['tok'][off:off+P].long().numpy().tobytes()).hexdigest()
    for stream in streams.values():
        for item in stream:
            meta=e3.split(item[0]).meta;i=item[1]
            if not bool(meta['exact'][i]) or int(meta['len'][i])>a.max_length:
                raise ValueError('ineligible locked item')
            expected=assigned.get('prompt_sha256',{}).get(f'{item[0]}:{item[1]}')
            if expected is not None and expected!=prompt_hash(item):raise AssertionError('locked prompt changed')
    if a.smoke_requests is not None:
        if a.smoke_requests<1:raise ValueError('positive smoke prefix required')
        streams={k:v[:a.smoke_requests] for k,v in streams.items()}
    items=sorted({i for stream in streams.values() for i in stream})
    sources=[Path(__file__),Path(__file__).with_name('prepare_output_confirmation.py'),Path(__file__).with_name('analyze_output_confirmation.py'),Path(__file__).with_name('test_output_confirmation.py'),Path(__file__).with_name('results')/'output_study/PREREG_FRESH_CONFIRMATION.md',Path(__file__).with_name('output_study.py'),Path(__file__).with_name('loss_study.py'),Path(__file__).with_name('optimizer_study.py'),Path(__file__).with_name('rollout.py')]+[Path(e3.__file__).with_name(n) for n in ('e3_views.py','e6_sim.py','e11_lora.py','moe.py')]
    manifest=dict(config=vars(a)|{'output_dir':str(a.output_dir),'locked_plan':str(a.locked_plan)},locked_plan_sha256=digest_file(a.locked_plan),arm_order=assigned['arm_order'],teacher_projection_sha256=digest_file(Path(e3.CACHE)/'lm_head.pt'),command=[sys.executable]+sys.argv,checkpoint='T1k12/e9_T1_12k.pt',checkpoint_sha256=digest_file(Path(e3.CACHE)/'ckpt/e9_T1_12k.pt'),source_sha256={str(p):digest_file(p) for p in sources},streams=streams,dev=dev,train_prompt_hashes={f'{n}:{i}':prompt_hash((n,i)) for n,i in items},dev_prompt_hashes=sorted(devhash),torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),deterministic_algorithms=True,cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    (a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
    lm=torch.load(Path(e3.CACHE)/'lm_head.pt',map_location='cuda',weights_only=True).float()
    teacher_reference=lm.clone()
    lh=LoraHead(load_trunk('T1k12'),r=8,K=1,seed=a.seed);lh.set_active(0)
    initial=lh.get_state(0)
    projection=None
    head_mode=False
    serve_projection=lambda h:F.linear(h,lm)
    @torch.no_grad()
    def raw_score(item):
        sp=e3.split(item[0]);data=sim.seq_data(sp.meta,sp.layer('final'),item[1]);f,tk,js,teach=data
        if len(js)>a.starts:
            sel=torch.linspace(0,len(js)-1,a.starts,device='cuda').long();js=js[sel];teach=teach[sel]
        pref=sim.prefix(lh.head,f[:-1],tk[1:])
        ids=run_chain_projected(lh.head,serve_projection,pref,js,step_fn=sim.step)
        hits=ids[:,:,0]==teach
        return dict(chain_tau=float((1+hits.long().cumprod(1).sum(1)).float().mean()),depth1_accuracy=float(hits[:,0].float().mean()),start_count=len(js),start_positions=js.tolist())
    @torch.no_grad()
    def score(item):
        return raw_score(item)
    def dev_score():return {d:[dict(item=i,**score(i)) for i in group] for d,group in dev.items()}
    lh.head.eval();lh.set_active(-1);base=raw_score(items[0])
    assert score(items[0])==base and base['start_count']>0
    frozen={f'{n}:{i}':score((n,i)) for n,i in items};initial_dev=dev_score()
    (a.output_dir/'frozen.json').write_text(json.dumps(dict(scores=frozen,dev=initial_dev,initial_adapter_matches_base=True),indent=2))
    print('FROZEN_DONE',len(frozen),flush=True)
    pbase,plora=lh.n_base_params(),lh.n_lora_params()
    fixed_specs={'output4':('lowrank',.001,4),'head1':('head',.0003,1),'head2':('head',.0003,2)}
    for kind,stream in streams.items():
      other='sql' if kind=='mathsql' else 'code'
      for arm_key in assigned['arm_order'][kind]:
        mode,lr,updates=fixed_specs[arm_key]
        label=f'{kind}_{arm_key}_seed{a.seed}'
        lh.unmerge()
        lh.load_state(0,initial)
        for p in lh.head.parameters():p.grad=None
        head_mode=mode=='head';lh.set_active(0 if head_mode else -1)
        projection=None if head_mode else DraftProjection(lm,mode=mode,rank=4,seed=a.seed)
        params=lh.params(0) if head_mode else list(projection.parameters())
        opt=fresh_optimizer(params,lr);rows=[];arm_start=time.perf_counter()
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();initial_merge_start=time.perf_counter()
        if head_mode:
            lh.set_active(-1);lh.merge(0);serve_projection=lambda h:F.linear(h,lm)
        else:
            serve_projection=projection.scoring_projection()
        torch.cuda.synchronize();initial_materialization_seconds=time.perf_counter()-initial_merge_start
        versions=a.output_dir/'model_versions'/label
        versions.mkdir(parents=True)
        def state_and_hash():
            state=lh.get_state(0) if head_mode else {n:p.detach().cpu().clone() for n,p in projection.named_parameters()}
            fingerprint=hashlib.sha256()
            for name,tensor in sorted(state.items()):
                fingerprint.update(name.encode());fingerprint.update(str(tuple(tensor.shape)).encode());fingerprint.update(str(tensor.dtype).encode());fingerprint.update(tensor.contiguous().numpy().tobytes())
            return state,fingerprint.hexdigest()
        initial_state,initial_parameter_sha256=state_and_hash()
        torch.save(initial_state,versions/'version0000.pt')
        version_trace=[dict(version=0,parameter_sha256=initial_parameter_sha256,weights_file=str(versions/'version0000.pt'))]
        for t,item in enumerate(stream):
         torch.cuda.synchronize();rowstart=time.perf_counter();lh.head.eval();s0=time.perf_counter()
         served=score(item)
         torch.cuda.synchronize();current_score_seconds=time.perf_counter()-s0;dev_start=time.perf_counter()
         devnow={d:[dict(item=i,**score(i)) for i in dev[d]] for d in ('math',other)} if t%a.dev_every==0 else None
         torch.cuda.synchronize();diagnostic_dev_seconds=time.perf_counter()-dev_start;scoring=current_score_seconds+diagnostic_dev_seconds
         prepare_start=time.perf_counter()
         if head_mode:lh.unmerge();lh.set_active(0)
         bt=e3.make_batch([item],['final'],{'final':1.0});context=bt['nxt'].numel();response=int(bt['mask'].sum())
         torch.cuda.synchronize();context_preparation_seconds=time.perf_counter()-prepare_start
         torch.cuda.synchronize();targetstart=time.perf_counter()
         with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
          target_prob=F.linear(bt['tgt'][bt['mask']].to(lm.dtype),lm).float().softmax(-1)
         torch.cuda.synchronize();targetseconds=time.perf_counter()-targetstart
         feature_seconds=0.;base_logit_seconds=0.;cached_features=None;base_logits=None
         if not head_mode:
          torch.cuda.synchronize();feature_start=time.perf_counter()
          with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
           cached_features=[o[bt['mask']].detach() for o in unroll(lh.head,bt,3,noise=False)]
          torch.cuda.synchronize();feature_seconds=time.perf_counter()-feature_start
          base_start=time.perf_counter()
          with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
           base_logits=[F.linear(h.to(lm.dtype),lm).float().detach() for h in cached_features]
          torch.cuda.synchronize();base_logit_seconds=time.perf_counter()-base_start
         losses=[];norms=[];components=[];backward_seconds=0.;optimizer_seconds=0.
         for u in range(updates):
          opt.zero_grad(set_to_none=True);torch.cuda.synchronize();update_start=time.perf_counter()
          with torch.autocast('cuda',dtype=torch.bfloat16):
           if head_mode:
            outputs=unroll(lh.head,bt,3,noise=False)
            loss,raw=recipe_loss(outputs,bt['tgt'],lm,bt['mask'],'mix0.1',target_prob)
           else:
            ce=[-(target_prob*projection.from_cached(base,h).float().log_softmax(-1)).sum(-1).mean() for base,h in zip(base_logits,cached_features)]
            loss=sum(ce);raw=dict(feature_by_depth=None,soft_ce_by_depth=[float(x.detach()) for x in ce],feature_coefficient=0.,soft_ce_coefficient=1.)
          if not torch.isfinite(loss):raise FloatingPointError('nonfinite output calibration loss')
          loss.backward();torch.cuda.synchronize();backward_seconds+=time.perf_counter()-update_start
          optimizer_start=time.perf_counter();gn=torch.nn.utils.clip_grad_norm_(params,.5)
          if not torch.isfinite(gn):raise FloatingPointError('nonfinite gradient')
          opt.step();torch.cuda.synchronize();optimizer_seconds+=time.perf_counter()-optimizer_start
          losses.append(float(loss.detach()));norms.append(float(gn));components.append(raw)
         if not head_mode and any(p.grad is not None for p in lh.head.parameters()):raise AssertionError('output-only gradients reached head')
         torch.cuda.synchronize();materialize_start=time.perf_counter()
         if head_mode:
            lh.set_active(-1);lh.merge(0);serve_projection=lambda h:F.linear(h,lm)
         else:
            serve_projection=projection.scoring_projection()
         torch.cuda.synchronize();materialization_seconds=time.perf_counter()-materialize_start
         lm_flops=2*lm.numel()*response*(1+6*updates) if head_mode else 2*lm.numel()*response*4
         head_flops=updates*3*(4*pbase+6*plora)*context if head_mode else 3*2*pbase*context
         residual_flops=0 if mode!='lowrank' else updates*3*6*sum(p.numel() for p in params)*response
         row=dict(request=t,served_model_version=t,materialized_model_version=t+1,item=item,preupdate=served,frozen=frozen[f'{item[0]}:{item[1]}'],dev=devnow,losses=losses,raw_components=components,gradient_norms=norms,clipped_updates=sum(x>.5 for x in norms),context_tokens=context,response_tokens=response,optimizer_updates=updates,
                  feature_regenerations=updates if head_mode else 1,head_backward_passes=updates*3 if head_mode else 0,
                  target_preparation_seconds=targetseconds,frozen_feature_seconds=feature_seconds,base_logit_preparation_seconds=base_logit_seconds,
                  backward_seconds=backward_seconds,optimizer_seconds=optimizer_seconds,scoring_seconds=scoring,
                  current_score_seconds=current_score_seconds,diagnostic_dev_seconds=diagnostic_dev_seconds,
                  context_preparation_seconds=context_preparation_seconds,postupdate_materialization_seconds=materialization_seconds,
                  mandatory_update_administration_seconds=context_preparation_seconds+targetseconds+feature_seconds+base_logit_seconds+backward_seconds+optimizer_seconds+materialization_seconds,
                  total_seconds=time.perf_counter()-rowstart,
                  total_training_seconds=targetseconds+feature_seconds+base_logit_seconds+backward_seconds+optimizer_seconds,
                  estimated_train_matmul_flops=head_flops+lm_flops+residual_flops,estimated_head_matmul_flops=head_flops,estimated_lm_matmul_flops=lm_flops,estimated_residual_matmul_flops=residual_flops)
         validate_cost_record(row)
         research_trace_start=time.perf_counter()
         teacher_unchanged=bool(torch.equal(lm,teacher_reference))
         if not teacher_unchanged:raise AssertionError('teacher projection changed during request')
         state,parameter_sha256=state_and_hash()
         state_steps=[int(value['step']) for value in opt.state.values()]
         if min(state_steps)!=max(state_steps) or min(state_steps)!=updates*(t+1):raise AssertionError('optimizer state counter mismatch')
         row.update(model_parameter_sha256=parameter_sha256,teacher_projection_sha256=manifest['teacher_projection_sha256'],teacher_projection_bitwise_unchanged=teacher_unchanged,optimizer_state_step_min=min(state_steps),optimizer_state_step_max=max(state_steps))
         weights_file=None
         if t+1 in {len(stream)//3,2*len(stream)//3,len(stream)}:
            weights_file=versions/f'version{t+1:04d}.pt'
            torch.save(state,weights_file)
         version_trace.append(dict(version=t+1,parameter_sha256=parameter_sha256,weights_file=None if weights_file is None else str(weights_file)))
         row['research_trace_and_checkpoint_seconds']=time.perf_counter()-research_trace_start
         row['total_seconds']=time.perf_counter()-rowstart
         rows.append(row)
         with (a.output_dir/f'{label}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
         if (t+1)%20==0:print(label,t+1,'gain',sum(r['preupdate']['chain_tau']-r['frozen']['chain_tau'] for r in rows)/len(rows),flush=True)
         del loss,bt,target_prob,cached_features,base_logits
         if head_mode:del outputs
         else:del ce
        lh.head.eval();final_dev={d:[dict(item=i,**score(i)) for i in dev[d]] for d in ('math',other)}
        if not torch.equal(lm,teacher_reference):raise AssertionError('teacher projection changed')
        saved=lh.get_state(0) if head_mode else {n:p.detach().cpu().clone() for n,p in projection.named_parameters()}
        state_path=a.output_dir/f'{label}_final.pt';torch.save(saved,state_path)
        optimizer_path=a.output_dir/f'{label}_final_optimizer.pt';torch.save(opt.state_dict(),optimizer_path)
        (versions/'version_trace.json').write_text(json.dumps(version_trace,indent=2))
        result=dict(label=label,arm_key=arm_key,version_trace=str(versions/'version_trace.json'),final_optimizer_state=str(optimizer_path),final_optimizer_sha256=digest_file(optimizer_path),mode=mode,updates=updates,initial_materialization_seconds=initial_materialization_seconds,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                    output_materialized_matrix_bytes=lm.numel()*lm.element_size() if not head_mode else 0,teacher_debug_clone_bytes=teacher_reference.numel()*teacher_reference.element_size(),
                    teacher_projection_bitwise_unchanged=True,lr=lr,stream=kind,seed=a.seed,trainable_parameters=sum(p.numel() for p in params),rows=rows,
                    initial_dev={d:initial_dev[d] for d in ('math',other)},final_dev=final_dev,final_state=str(state_path),final_state_sha256=digest_file(state_path),
                    arm_seconds=time.perf_counter()-arm_start,mean_prequential_tau=sum(r['preupdate']['chain_tau'] for r in rows)/len(rows),mean_frozen_tau=sum(r['frozen']['chain_tau'] for r in rows)/len(rows),
                    caveats=['Fresh development confirmation, not sealed test; common output4/LR.001 and head1/head2/LR.0003 fixed before outcomes.',
                             'Original teacher/verifier projection immutable; all adapted projection state is draft-only.',
                             'Outputarms optimize softCE only with detached frozenhead features; fullheadLoRA uses feature+0.1softCE baseline.',
                             'All frozenfeature,baselogit,target work charged; cachedonceperrequest reuse valid because outputarms freeze head/baseprojection.',
                             'Cached teacher trajectories, bounded actualgreedychainstarts, no sealedtest orlive serving.'])
        (a.output_dir/f'{label}.json').write_text(json.dumps(result,indent=2));print('ARM_DONE',label,result['mean_prequential_tau']-result['mean_frozen_tau'],flush=True)
        serve_projection=lambda h:F.linear(h,lm)
        lh.unmerge();lh.set_active(-1)
        del opt,projection;projection=None;gc.collect();torch.cuda.empty_cache()
    print('ALL_DONE',time.perf_counter()-started,flush=True)


if __name__=='__main__':main()

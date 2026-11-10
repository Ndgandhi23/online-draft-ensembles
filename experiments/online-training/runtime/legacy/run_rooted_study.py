"""Rooted teacher-forced accepted-path baseline audit, consumed development IDs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from optimizer_study import digest_file,fresh_optimizer
from run_output_budget_study import MANDATORY_COST_FIELDS,validate_cost_record


def select_roots(lo,hi,length,horizon=3,cap=64):
    end=min(hi-horizon+1,length-horizon-1)
    if cap<1 or end<=lo:raise ValueError('no eligible response roots')
    count=min(cap,end-lo)
    return list(range(lo,end)) if count==end-lo else [lo+(end-lo-1)*i//(count-1) for i in range(count)] if count>1 else [lo]


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output-dir',type=Path,required=True);ap.add_argument('--smoke-requests',type=int,default=None);ap.add_argument('--lrs',default='1e-4,3e-4');a=ap.parse_args()
 if a.output_dir.exists():raise ValueError('fresh output directory required')
 import torch
 import torch.nn.functional as F
 from rollout import unroll
 from loss_study import recipe_loss
 from rooted_rollout import rooted_unroll,parallel_unroll_pairs,pair_loss
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'MoEficationSetUp/code'))
 import e3_views as e3
 import e6_sim as sim
 from e11_lora import LoraHead,load_trunk
 torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(0)
 if not torch.cuda.is_available():raise RuntimeError('CUDA required; no downloads')
 started=time.perf_counter();a.output_dir.mkdir(parents=True)
 old_path=Path('experiments/online-training/results/output_study/budget_extension_seed0_v1/manifest.json');old=json.loads(old_path.read_text())
 streams={k:[tuple(item) for item in v] for k,v in old['streams'].items()}
 if a.smoke_requests is not None:streams={k:v[:a.smoke_requests] for k,v in streams.items()}
 dev={k:[tuple(item) for item in v] for k,v in old['dev'].items()}
 items=sorted({i for stream in streams.values() for i in stream})
 fresh=json.loads(Path('experiments/online-training/results/output_study/fresh_confirmation_v1/locked_plan.json').read_text())
 forbidden={tuple(item) for assigned in fresh['by_seed'].values() for item in assigned['unique_training_ids']}|{tuple(item) for item in fresh['reserved_ids']}
 if set(items)&forbidden:raise AssertionError('study overlaps reserved/freshconfirmation IDs')
 root_plan={}
 for item in items:
  m=e3.split(item[0]).meta;i=item[1];root_plan[f'{item[0]}:{i}']=select_roots(int(m['lo'][i]),int(m['hi'][i]),int(m['len'][i]))
 sources=[Path(__file__),Path(__file__).with_name('rooted_rollout.py'),Path(__file__).with_name('rollout.py'),Path(__file__).with_name('loss_study.py'),Path(__file__).with_name('results')/'rooted_rollout/PREREG_STAGE1.md',Path(sim.__file__),Path(e3.__file__)]
 manifest=dict(command=[sys.executable]+sys.argv,streams=streams,dev=dev,training_roots=root_plan,source_sha256={str(p):digest_file(p) for p in sources},checkpoint_sha256=digest_file(Path(e3.CACHE)/'ckpt/e9_T1_12k.pt'),teacher_projection_sha256=digest_file(Path(e3.CACHE)/'lm_head.pt'),old_manifest_sha256=digest_file(old_path),seed=0,horizon=3,root_cap=64,evaluation_start_cap=32,loss_scale='sumdepthmeanroots_orresponse;pairmeanreportedseparately',prefix_kv_gradient='detachedforlatersteps;rootretainsitsownprefixforwardgradient',precision_caveat='BF16rope_p/e3rope trigprecisiondiffers;FP32parityestablished;futureprecisioncontrolrequired',gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,fresh_and_live_reserved_overlap=0)
 (a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
 lm=torch.load(Path(e3.CACHE)/'lm_head.pt',map_location='cuda',weights_only=True).float();teacher_reference=lm.clone()
 lh=LoraHead(load_trunk('T1k12'),r=8,K=1,seed=0);lh.set_active(-1);initial=lh.get_state(0)
 @torch.no_grad()
 def score(item):
  sp=e3.split(item[0]);f,tk,js,teach=sim.seq_data(sp.meta,sp.layer('final'),item[1])
  if len(js)>32:
   chosen=torch.linspace(0,len(js)-1,32,device='cuda').long();js,teach=js[chosen],teach[chosen]
  pref=sim.prefix(lh.head,f[:-1],tk[1:]);ids=sim.run_chain(lh.head,lm,pref,js,teach);hits=ids[:,:,0]==teach
  return dict(chain_tau=float((1+hits.long().cumprod(1).sum(1)).float().mean()),start_positions=js.tolist(),start_count=len(js),depth1_accuracy=float(hits[:,0].float().mean()))
 lh.head.eval();frozen={f'{n}:{i}':score((n,i)) for n,i in items};initial_dev={d:[dict(item=item,**score(item)) for item in group] for d,group in dev.items()}
 (a.output_dir/'frozen.json').write_text(json.dumps(dict(scores=frozen,dev=initial_dev),indent=2));print('FROZEN_DONE',len(items),flush=True)
 pbase,plora=lh.n_base_params(),lh.n_lora_params()
 for stream_name,stream in streams.items():
  other='sql' if stream_name=='mathsql' else 'code'
  for method in ('rooted','paired','full'):
   for lr in map(float,a.lrs.split(',')):
    label=f'{stream_name}_{method}_lr{lr:g}';lh.unmerge();lh.load_state(0,initial);lh.set_active(-1)
    for p in lh.params(0):p.grad=None
    opt=fresh_optimizer(lh.params(0),lr);rows=[];arm_start=time.perf_counter();torch.cuda.synchronize();init_start=time.perf_counter();lh.merge(0);torch.cuda.synchronize();initial_materialization=time.perf_counter()-init_start
    for t,item in enumerate(stream):
     torch.cuda.synchronize();row_start=time.perf_counter();current_start=time.perf_counter();served=score(item);current_score=time.perf_counter()-current_start
     dev_start=time.perf_counter();dev_now={d:[dict(item=i,**score(i)) for i in dev[d]] for d in ('math',other)} if t%20==0 else None;torch.cuda.synchronize();diagnostic_dev=time.perf_counter()-dev_start
     prepare_start=time.perf_counter();lh.unmerge();lh.set_active(0);sp=e3.split(item[0]);m=sp.meta;i=item[1];off,L=int(m['off'][i]),int(m['len'][i]);lo,hi=int(m['lo'][i]),int(m['hi'][i])
     features=sp.layer('final')[off:off+L].cuda().float();tokens=m['tok'][off:off+L].cuda().long();roots=torch.tensor(root_plan[f'{item[0]}:{i}'],device='cuda');mask=torch.zeros(1,L-1,dtype=torch.bool,device='cuda');mask[:,lo:hi]=True
     batch=dict(feats={'final':features[:-1][None]},nxt=tokens[1:][None],tgt=features[1:][None],mask=mask)
     positions=[list(range(lo,hi)) for _ in range(3)] if method=='full' else [[j+depth for j in roots.tolist()] for depth in range(3)]
     union=sorted({position for group in positions for position in group});index={position:k for k,position in enumerate(union)}
     select=torch.tensor(union,device='cuda');gather=[torch.tensor([index[position] for position in group],device='cuda') for group in positions]
     torch.cuda.synchronize();context_seconds=time.perf_counter()-prepare_start
     teacher_start=time.perf_counter()
     with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
      teacher_probability=F.linear(features[select+1].to(lm.dtype),lm).float().softmax(-1);probabilities=[teacher_probability[index] for index in gather]
     torch.cuda.synchronize();teacher_seconds=time.perf_counter()-teacher_start
     opt.zero_grad(set_to_none=True);torch.cuda.synchronize();forward_start=time.perf_counter()
     with torch.autocast('cuda',dtype=torch.bfloat16):
      if method=='full':outputs=unroll(lh.head,batch,3,noise=False)
      else:outputs=(rooted_unroll if method=='rooted' else parallel_unroll_pairs)(lh.head,features,tokens,roots,3)
     torch.cuda.synchronize();forward_seconds=time.perf_counter()-forward_start;loss_start=time.perf_counter()
     with torch.autocast('cuda',dtype=torch.bfloat16):
      if method=='full':loss,parts=recipe_loss(outputs,batch['tgt'],lm,mask,'mix0.1',probabilities[0])
      else:loss,parts=pair_loss(outputs,lm,probabilities)
     torch.cuda.synchronize();loss_seconds=time.perf_counter()-loss_start;backward_start=time.perf_counter();loss.backward();torch.cuda.synchronize();backward_seconds=time.perf_counter()-backward_start
     optimizer_start=time.perf_counter();norm=torch.nn.utils.clip_grad_norm_(lh.params(0),.5)
     if not torch.isfinite(norm):raise FloatingPointError('nonfinite gradient')
     opt.step();torch.cuda.synchronize();optimizer_seconds=time.perf_counter()-optimizer_start
     materialize_start=time.perf_counter();lh.set_active(-1);lh.merge(0);torch.cuda.synchronize();materialization_seconds=time.perf_counter()-materialize_start
     S=len(roots);loss_positions=3*(hi-lo if method=='full' else S);context=L-1
     train_context=context*3 if method!='rooted' else context+2*S
     row=dict(request=t,item=item,served_model_version=t,materialized_model_version=t+1,preupdate=served,frozen=frozen[f'{item[0]}:{i}'],dev=dev_now,comparison_roots=roots.tolist(),training_roots=roots.tolist() if method!='full' else None,
              root_count=S if method!='full' else 0,root_duplicate_count=0,loss_positions=loss_positions,unique_depth_position_pairs=len({(d,p) for d,group in enumerate(positions) for p in group}),unique_teacher_target_positions=len(union),teacher_target_duplicate_uses=loss_positions-len(union),
              context_tokens=context,response_tokens=hi-lo,recursive_forward_tokens=train_context,loss=float(loss.detach()),pair_mean_loss=float(loss.detach())/3,raw_components=parts,gradient_norm=float(norm),clipped_update=bool(norm>.5),
              current_score_seconds=current_score,diagnostic_dev_seconds=diagnostic_dev,context_preparation_seconds=context_seconds,target_preparation_seconds=teacher_seconds,frozen_feature_seconds=0.,base_logit_preparation_seconds=0.,forward_seconds=forward_seconds,loss_seconds=loss_seconds,backward_seconds=forward_seconds+loss_seconds+backward_seconds,backward_only_seconds=backward_seconds,
              optimizer_seconds=optimizer_seconds,postupdate_materialization_seconds=materialization_seconds,mandatory_update_administration_seconds=context_seconds+teacher_seconds+forward_seconds+loss_seconds+backward_seconds+optimizer_seconds+materialization_seconds,total_seconds=time.perf_counter()-row_start,
              estimated_train_matmul_flops=(4*pbase+6*plora)*train_context+2*lm.numel()*(len(union)+2*loss_positions),prefix_kv_detached_for_later_steps=method=='rooted')
     validate_cost_record(row);rows.append(row)
     with (a.output_dir/f'{label}.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')
     if (t+1)%20==0:print(label,t+1,'gain',sum(r['preupdate']['chain_tau']-r['frozen']['chain_tau'] for r in rows)/len(rows),flush=True)
     del features,tokens,batch,teacher_probability,probabilities,outputs,loss
    final_dev={d:[dict(item=i,**score(i)) for i in dev[d]] for d in ('math',other)};assert torch.equal(lm,teacher_reference)
    state_path=a.output_dir/f'{label}_final.pt';torch.save(lh.get_state(0),state_path)
    result=dict(label=label,method=method,lr=lr,stream=stream_name,seed=0,rows=rows,initial_dev={d:initial_dev[d] for d in ('math',other)},final_dev=final_dev,initial_materialization_seconds=initial_materialization,arm_seconds=time.perf_counter()-arm_start,mean_prequential_tau=sum(r['preupdate']['chain_tau'] for r in rows)/len(rows),mean_frozen_tau=sum(r['frozen']['chain_tau'] for r in rows)/len(rows),teacher_projection_bitwise_unchanged=True,final_state=str(state_path),final_state_sha256=digest_file(state_path),caveats=['Consumed development streams, no freshconfirmation/testreuse.','Rootedteacherforcedacceptedpath with cachedprefixKVdetachedforlatersteps,notfullyonpolicytokens.','KnownHASScontextalignment priorart; fidelitybaselineaudit. BF16precision/gradienttreatment controlsneededbeforeattribution.'])
    (a.output_dir/f'{label}.json').write_text(json.dumps(result,indent=2));print('ARM_DONE',label,result['mean_prequential_tau']-result['mean_frozen_tau'],flush=True);lh.unmerge();lh.set_active(-1);del opt;gc.collect();torch.cuda.empty_cache()
 print('ALL_DONE',time.perf_counter()-started,flush=True)


if __name__=='__main__':main()

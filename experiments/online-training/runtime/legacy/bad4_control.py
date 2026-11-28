"""Preapproved BAD4 fixed-rate diagnostic control; see normalized_study/DESIGN.md."""
import argparse
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from replay_study import setup,digest

ROOT=Path(__file__).resolve().parent
GROUPS={'all8':['fc','q','k','v','o','gate','up','down'],'fc':['fc'],
        'ffn':['gate','up','down'],'attention':['q','k','v','o']}


def select_parameters(lh,group):
    names=GROUPS[group]
    selected=[]
    for name,layer in lh.lins.items():
        if name in names:
            selected.extend([layer.A[0],layer.B[0]])
        else:
            for p in [layer.A[0],layer.B[0]]:p.requires_grad_(False)
            # Remove inactive zero adapters so their matmuls do not inflate cost.
            setattr(lh.head,name,layer.base)
    return selected


def prepare(a):
    base=json.loads(a.base_manifest.read_text())
    if base['requests']!=60 or base['seed']!=0 or base['max_starts']!=32:
        raise ValueError('expected frozen seed0 sixty-request base manifest')
    base.update(parent_manifest_sha256=digest(a.base_manifest),nominal_etas=[1.2e-3],
        steps_per_request=[4],command=sys.argv,
        source_sha256={p.name:digest(p) for p in [Path(__file__),ROOT/'normalized_study.py',ROOT/'budget_study.py',ROOT/'replay_study.py',ROOT/'rollout.py',ROOT/'locality_study.py']})
    base['reference_frozen_sha256']={stream:digest(ROOT/'normalized_study/pilot_s0'/f'{stream}_eta0_u0.json') for stream in base['streams']}
    a.manifest.parent.mkdir(parents=True,exist_ok=True)
    with a.manifest.open('x') as f:json.dump(base,f,indent=2)
    print(a.manifest,flush=True)


def run(a):
    import torch
    import torch.nn.functional as F
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    from rollout import unroll,objective
    e3=setup()
    from e11_lora import LoraHead,load_trunk
    import e6_sim as sim
    m=json.loads(a.manifest.read_text())
    for name,h in m['source_sha256'].items():
        if digest(ROOT/name)!=h:raise ValueError('source changed '+name)
    for stream,expected in m['reference_frozen_sha256'].items():
        if digest(ROOT/'normalized_study/pilot_s0'/f'{stream}_eta0_u0.json')!=expected:raise ValueError('frozen reference changed')
    if a.output.exists():raise ValueError('fresh output required')
    a.output.mkdir(parents=True);(a.output/'manifest.json').write_text(a.manifest.read_text())
    lm=torch.load(Path(e3.CACHE)/'lm_head.pt',map_location='cuda',weights_only=True).float()
    @torch.no_grad()
    def score(lh,item):
        lh.set_active(-1);lh.merge(0)
        try:
            sp=e3.split(item[0]);data=sim.seq_data(sp.meta,sp.layer('final'),item[1],1)
            if data is None:raise ValueError('no starts')
            f,tk,js,teach=data;idx=torch.linspace(0,len(js)-1,min(len(js),m['max_starts']),device='cuda').long()
            js,teach=js[idx],teach[idx];pref=sim.prefix(lh.head,f[:-1],tk[1:]);ids=sim.run_chain(lh.head,lm,pref,js,teach)
            accepted=(ids[:,:,0]==teach).long().cumprod(1).sum(1)
            return dict(tau_chain=float(1+accepted.float().mean()),top1=float((ids[:,0,0]==teach[:,0]).float().mean()),
                starts=js.cpu().tolist(),accepted=accepted.cpu().tolist(),nstarts=len(js))
        finally:lh.unmerge();lh.set_active(0)
    flags=dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        torch_version=torch.__version__)
    probes=[]
    probe_items=next(iter(m['streams'].values()))[:2]
    for repeat in range(2):
        torch.manual_seed(m['seed'])
        lh=LoraHead(load_trunk('T1k12'),r=8,K=1,seed=m['seed']);lh.set_active(0);lh.head.eval()
        params=select_parameters(lh,'all8');opt=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),weight_decay=0)
        trace=[]
        for item in probe_items:
            pre=score(lh,item);bt=e3.make_batch([tuple(item)],['final'],{'final':1.0})
            losses=[]
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=unroll(lh.head,bt,3,noise=False)
                    loss,_=objective(out,bt['tgt'],lm,bt['mask'],valid=torch.ones_like(bt['mask']),mode='uniform')
                loss.backward();gn=torch.nn.utils.clip_grad_norm_(params,.5);opt.step()
                losses.append([float(loss.detach()),float(gn)]);del out,loss
            trace.append(dict(item=item,preupdate=pre,loss_gradnorm=losses))
        state=lh.get_state(0);state_hash=hashlib.sha256(b''.join(state[k].numpy().tobytes() for k in sorted(state))).hexdigest()
        probes.append(dict(trace=trace,adapter_sha256=state_hash))
        del lh,opt,bt,state;gc.collect();torch.cuda.empty_cache()
    passed=probes[0]==probes[1]
    with (a.output/'deterministic_probe.json').open('x') as f:json.dump(dict(flags=flags,passed=passed,replicates=probes),f,indent=2)
    if not passed:raise AssertionError('duplicated baseline diverged; main run stopped')
    print('DETERMINISTIC_DUPLICATE_PASSED',flags,flush=True)
    if a.probe_only:return
    def vector(params):return torch.cat([p.detach().flatten() for p in params]).clone()
    @torch.no_grad()
    def teacher_kl(model,bt):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            outputs=unroll(model,bt,m['horizon'],noise=False)
            target_logits=F.linear(bt['tgt'][bt['mask']].to(lm.dtype),lm).float()
            teacher_log=target_logits.log_softmax(-1);teacher_prob=teacher_log.exp()
            values=[]
            for out in outputs:
                logits=F.linear(out[bt['mask']].to(lm.dtype),lm).float()
                values.append(float((teacher_prob*(teacher_log-logits.log_softmax(-1))).sum(-1).mean()))
        return values,logits.log_softmax(-1).detach()
    summaries=[]
    for stream,items in m['streams'].items():
        reference=json.loads((ROOT/'normalized_study/pilot_s0'/f'{stream}_eta0_u0.json').read_text())
        frozen=[r['preupdate'] for r in reference['rows']]
        configs=[('all8',1.2e-3,4)]
        for group,eta,steps in configs:
            lr=eta/steps if steps else 0
            torch.manual_seed(m['seed'])
            lh=LoraHead(load_trunk('T1k12'),r=m['rank'],K=1,seed=m['seed']);lh.set_active(0);lh.head.eval()
            params=select_parameters(lh,group if group!='frozen' else 'all8')
            opt=torch.optim.AdamW(params,lr=lr,betas=(.9,.95),weight_decay=0)
            rows=[];initial_vector=vector(params);cumulative_path=0.0
            for step,item in enumerate(items):
                torch.cuda.synchronize();score_start=time.perf_counter()
                pre=score(lh,item)
                torch.cuda.synchronize();score_seconds=time.perf_counter()-score_start
                if step==0 and frozen is not None:assert pre==frozen[0]
                updates=[];prep_seconds=0.0;diagnostic_seconds=0.0;delta_logging_seconds=0.0;kl_before=None;kl_after=None;output_drift=None;request_delta=0.0;global_delta=0.0
                if group!='frozen':
                    prep_start=time.perf_counter()
                    bt=e3.make_batch([tuple(item)],['final'],{'final':1.0})
                    torch.cuda.synchronize();prep_seconds=time.perf_counter()-prep_start
                    valid=torch.ones_like(bt['mask'])
                    torch.cuda.synchronize();diag_start=time.perf_counter()
                    request_vector=vector(params);kl_before,log_before=teacher_kl(lh.head,bt)
                    torch.cuda.synchronize();diagnostic_seconds+=time.perf_counter()-diag_start
                    for _ in range(steps):
                        delta_start=time.perf_counter();before_vector=vector(params)
                        torch.cuda.synchronize();delta_logging_seconds+=time.perf_counter()-delta_start
                        torch.cuda.synchronize();start=time.perf_counter();opt.zero_grad(set_to_none=True)
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            out=unroll(lh.head,bt,m['horizon'],noise=False)
                            loss,_=objective(out,bt['tgt'],lm,bt['mask'],valid=valid,mode='uniform')
                        loss.backward();gn=torch.nn.utils.clip_grad_norm_(params,.5)
                        if not torch.isfinite(gn):raise FloatingPointError('gradient nonfinite')
                        opt.step();torch.cuda.synchronize()
                        core_seconds=time.perf_counter()-start
                        delta_start=time.perf_counter();after_vector=vector(params)
                        step_delta=float((after_vector-before_vector).norm());cumulative_path+=step_delta
                        torch.cuda.synchronize();delta_logging_seconds+=time.perf_counter()-delta_start
                        updates.append(dict(loss=float(loss.detach()),grad_norm=float(gn),update_seconds=core_seconds,actual_lora_parameter_delta_norm=step_delta,cumulative_parameter_path_norm=cumulative_path,
                            context_tokens=bt['nxt'].numel(),recursive_context_tokens=bt['nxt'].numel()*m['horizon'],response_tokens=int(bt['mask'].sum())))
                        del out,loss
                    torch.cuda.synchronize();diag_start=time.perf_counter()
                    kl_after,log_after=teacher_kl(lh.head,bt)
                    output_drift=float((log_before.exp()*(log_before-log_after)).sum(-1).mean())
                    request_delta=float((after_vector-request_vector).norm());global_delta=float((after_vector-initial_vector).norm())
                    torch.cuda.synchronize();diagnostic_seconds+=time.perf_counter()-diag_start
                    del bt,log_before,log_after
                rows.append(dict(step=step,item=item,preupdate=pre,updates=updates,score_seconds=score_seconds,cached_teacher_prep_seconds=prep_seconds,training_with_prep_seconds=prep_seconds+sum(u['update_seconds'] for u in updates),nominal_eta=eta,
                    kl_teacher_to_draft_before_by_depth=kl_before,kl_teacher_to_draft_after_by_depth=kl_after,
                    diagnostic_kl_seconds=diagnostic_seconds,current_output_kl_before_to_after_final_depth=output_drift,delta_logging_seconds=delta_logging_seconds,
                    request_parameter_delta_norm=request_delta,global_parameter_displacement_norm=global_delta,cumulative_parameter_path_norm=cumulative_path))
                if step%20==0:print(stream,group,lr,step,pre['tau_chain'],flush=True)
            if group=='frozen':frozen=[r['preupdate'] for r in rows]
            dev=[dict(item=x,score=score(lh,x)) for x in m['dev']]
            result=dict(stream=stream,group=group,lr=lr,updates_per_request=steps,nominal_eta=eta,trainable_parameters=sum(p.numel() for p in params) if group!='frozen' else 0,
                optimizer=m['optimizer'],rows=rows,final_dev=dev)
            name=f'{stream}_eta{eta:g}_u{steps}'
            with (a.output/(name+'.json')).open('x') as f:json.dump(result,f,indent=2)
            updates=[u for r in rows for u in r['updates']]
            summary=dict(stream=stream,group=group,lr=lr,updates_per_request=steps,nominal_eta=eta,trainable_parameters=result['trainable_parameters'],
                mean_tau=sum(r['preupdate']['tau_chain'] for r in rows)/len(rows),
                mean_top1=sum(r['preupdate']['top1'] for r in rows)/len(rows),
                update_seconds=sum(u['update_seconds'] for u in updates),
                cached_teacher_prep_seconds=sum(r['cached_teacher_prep_seconds'] for r in rows),
                training_with_prep_seconds=sum(r['training_with_prep_seconds'] for r in rows),
                diagnostic_kl_seconds=sum(r['diagnostic_kl_seconds'] for r in rows),delta_logging_seconds=sum(r['delta_logging_seconds'] for r in rows),
                final_parameter_displacement_norm=rows[-1]['global_parameter_displacement_norm'],cumulative_parameter_path_norm=cumulative_path,
                mean_output_drift_final_depth=sum(r['current_output_kl_before_to_after_final_depth'] for r in rows)/len(rows) if steps else None,
                mean_current_kl_change_final_depth=sum(r['kl_teacher_to_draft_after_by_depth'][-1]-r['kl_teacher_to_draft_before_by_depth'][-1] for r in rows)/len(rows) if steps else None,
                median_warm_update_seconds=sorted(u['update_seconds'] for u in updates[10:])[len(updates[10:])//2] if len(updates)>10 else None,
                context_tokens=sum(u['context_tokens'] for u in updates),optimizer_steps=len(updates))
            summaries.append(summary);print('COMPLETE',summary,flush=True)
            torch.save(dict(lora=lh.get_state(0),optimizer=opt.state_dict()),a.output/(name+'_state.pt'))
            del lh,opt;gc.collect();torch.cuda.empty_cache()
            with (a.output/'summary.json').open('w') as f:json.dump(dict(manifest_sha256=digest(a.manifest),command=sys.argv,device=torch.cuda.get_device_name(),determinism=flags,results=summaries),f,indent=2)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path)
    ap.add_argument('--seed',type=int,default=0);ap.add_argument('--requests',type=int,default=60);ap.add_argument('--max-length',type=int,default=512)
    ap.add_argument('--base-manifest',type=Path,default=ROOT/'budget_study/manifest_s0.json')
    ap.add_argument('--probe-only',action='store_true')
    a=ap.parse_args()
    if a.prepare:prepare(a)
    else:
        if a.output is None:raise ValueError('output required')
        run(a)


if __name__=='__main__':main()

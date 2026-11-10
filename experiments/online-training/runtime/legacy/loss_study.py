"""Prequential online feedback recipe study. See results/loss_study/PREREG.md."""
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


def recipe_coefficients(recipe):
    if recipe == 'feature':
        return 1.1, 0.0
    if recipe == 'token':
        return 0.0, 1.1
    if recipe.startswith('mix'):
        ratio = float(recipe[3:])
        if ratio > 0:
            return 1.1/(1+ratio),1.1*ratio/(1+ratio)
    raise ValueError('unknown recipe')


def recipe_loss(outputs, target, lm, mask, recipe, target_prob=None):
    import torch
    import torch.nn.functional as F
    fw,cw=recipe_coefficients(recipe)
    if not mask.any():
        raise ValueError('empty response mask')
    tgt=target[mask].detach().float()
    if cw and target_prob is None:
        with torch.no_grad():
            target_prob=F.linear(tgt.to(lm.dtype),lm).float().softmax(-1)
    if target_prob is not None:
        target_prob=target_prob.detach()
    total=outputs[0].sum()*0
    features=[];tokens=[]
    for output in outputs:
        pred=output[mask]
        feature=F.smooth_l1_loss(pred.float(),tgt) if fw else None
        token=-(target_prob*F.linear(pred.to(lm.dtype),lm).float().log_softmax(-1)).sum(-1).mean() if cw else None
        if feature is not None:
            total=total+fw*feature
            features.append(float(feature.detach()))
        if token is not None:
            total=total+cw*token
            tokens.append(float(token.detach()))
    if not torch.isfinite(total):
        raise FloatingPointError('nonfinite recipe loss')
    return total,dict(feature_by_depth=features or None,soft_ce_by_depth=tokens or None,feature_coefficient=fw,soft_ce_coefficient=cw)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--requests',type=int,default=60)
    ap.add_argument('--updates',type=int,default=2)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--max-length',type=int,default=512)
    ap.add_argument('--starts',type=int,default=16)
    ap.add_argument('--dev-every',type=int,default=20)
    ap.add_argument('--lrs',default='1e-4,3e-4')
    ap.add_argument('--recipes',default='feature,token,mix0.03,mix0.1,mix0.3,mix1.0')
    ap.add_argument('--streams',default='return,alternating')
    ap.add_argument('--repeats',type=int,default=1)
    a=ap.parse_args()
    if min(a.requests,a.updates,a.starts,a.dev_every,a.repeats)<1 or a.output_dir.exists():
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
    def candidates(split):
        m=e3.split(split).meta
        return [(split,i) for i in range(len(m['len'])) if bool(m['exact'][i]) and 8<int(m['len'][i])<=a.max_length and int(m['lo'][i])<int(m['len'][i])-7 and int(m['hi'][i])>int(m['lo'][i])]
    def prompt_hash(item):
        m=e3.split(item[0]).meta;i=item[1];off=int(m['off'][i]);lo=int(m['lo'][i])
        return hashlib.sha256(m['tok'][off:off+lo+1].long().numpy().tobytes()).hexdigest()
    dev={d:candidates(s)[:2] for d,s in dict(math='math_dev11',code='code_dev11').items()}
    if any(len(items)!=2 for items in dev.values()):raise ValueError('insufficient dev prompts')
    devhash={prompt_hash(i) for items in dev.values() for i in items}
    pools={}
    for domain,split in dict(math='gsm_train11',code='code_train11').items():
        pools[domain]=[item for item in candidates(split) if prompt_hash(item) not in devhash]
        random.Random(a.seed).shuffle(pools[domain])
    streams={kind:make_stream(kind,a.requests,pools) for kind in a.streams.split(',')}
    items=sorted({i for stream in streams.values() for i in stream})
    sources=[Path(__file__),Path(__file__).with_name('optimizer_study.py'),Path(__file__).with_name('rollout.py')]+[Path(e3.__file__).with_name(n) for n in ('e3_views.py','e6_sim.py','e11_lora.py','moe.py')]
    manifest=dict(config=vars(a)|{'output_dir':str(a.output_dir)},command=[sys.executable]+sys.argv,checkpoint='T1k12/e9_T1_12k.pt',checkpoint_sha256=digest_file(Path(e3.CACHE)/'ckpt/e9_T1_12k.pt'),source_sha256={str(p):digest_file(p) for p in sources},streams=streams,dev=dev,train_prompt_hashes={f'{n}:{i}':prompt_hash((n,i)) for n,i in items},dev_prompt_hashes=sorted(devhash),torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),deterministic_algorithms=True,cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    (a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
    lm=torch.load(Path(e3.CACHE)/'lm_head.pt',map_location='cuda',weights_only=True).float()
    lh=LoraHead(load_trunk('T1k12'),r=8,K=1,seed=a.seed);lh.set_active(0)
    initial=lh.get_state(0)
    @torch.no_grad()
    def raw_score(item):
        sp=e3.split(item[0]);data=sim.seq_data(sp.meta,sp.layer('final'),item[1]);f,tk,js,teach=data
        if len(js)>a.starts:
            sel=torch.linspace(0,len(js)-1,a.starts,device='cuda').long();js=js[sel];teach=teach[sel]
        pref=sim.prefix(lh.head,f[:-1],tk[1:]);ids=sim.run_chain(lh.head,lm,pref,js,teach)
        hits=ids[:,:,0]==teach
        return dict(chain_tau=float((1+hits.long().cumprod(1).sum(1)).float().mean()),depth1_accuracy=float(hits[:,0].float().mean()),start_count=len(js),start_positions=js.tolist())
    @torch.no_grad()
    def score(item):
        lh.set_active(-1);lh.merge(0)
        try:return raw_score(item)
        finally:lh.unmerge();lh.set_active(0)
    def dev_score():return {d:[dict(item=i,**score(i)) for i in group] for d,group in dev.items()}
    lh.head.eval();lh.set_active(-1);base=raw_score(items[0]);lh.set_active(0)
    assert score(items[0])==base and base['start_count']>0
    frozen={f'{n}:{i}':score((n,i)) for n,i in items};initial_dev=dev_score()
    (a.output_dir/'frozen.json').write_text(json.dumps(dict(scores=frozen,dev=initial_dev,initial_adapter_matches_base=True),indent=2))
    print('FROZEN_DONE',len(frozen),flush=True)
    pbase,plora=lh.n_base_params(),lh.n_lora_params()
    for kind,stream in streams.items():
      for recipe in a.recipes.split(','):
       fw,cw=recipe_coefficients(recipe)
       for lr in map(float,a.lrs.split(',')):
        for repeat in range(a.repeats):
         label=f'{kind}_{recipe}_lr{lr:g}_repeat{repeat}'
         lh.load_state(0,initial);opt=fresh_optimizer(lh.params(0),lr);rows=[];arm_start=time.perf_counter()
         for t,item in enumerate(stream):
          torch.cuda.synchronize();rowstart=time.perf_counter();lh.head.eval();s0=time.perf_counter()
          served=score(item);devnow=dev_score() if t%a.dev_every==0 else None
          torch.cuda.synchronize();scoring=time.perf_counter()-s0
          lh.head.train();bt=e3.make_batch([item],['final'],{'final':1.0});context=bt['nxt'].numel();response=int(bt['mask'].sum())
          torch.cuda.synchronize();targetstart=time.perf_counter();target_prob=None
          if cw:
           with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            target_prob=F.linear(bt['tgt'][bt['mask']].to(lm.dtype),lm).float().softmax(-1)
          torch.cuda.synchronize();targetseconds=time.perf_counter()-targetstart
          losses=[];norms=[];raw=[];update_seconds=0.
          for u in range(a.updates):
           opt.zero_grad(set_to_none=True);torch.cuda.synchronize();update_start=time.perf_counter()
           with torch.autocast('cuda',dtype=torch.bfloat16):
            outputs=unroll(lh.head,bt,3,noise=False)
            loss,components=recipe_loss(outputs,bt['tgt'],lm,bt['mask'],recipe,target_prob)
           loss.backward();gn=torch.nn.utils.clip_grad_norm_(lh.params(0),.5)
           if not torch.isfinite(gn):raise FloatingPointError('nonfinite gradient')
           opt.step();torch.cuda.synchronize();update_seconds+=time.perf_counter()-update_start
           losses.append(float(loss.detach()));norms.append(float(gn));raw.append(components)
          row=dict(request=t,item=item,preupdate=served,frozen=frozen[f'{item[0]}:{item[1]}'],dev=devnow,losses=losses,raw_components=raw,gradient_norms=norms,clipped_updates=sum(x>.5 for x in norms),context_tokens=context,response_tokens=response,optimizer_updates=a.updates,recursive_context_tokens=context*3*a.updates,estimated_train_matmul_flops=a.updates*3*(4*pbase+6*plora)*context+(2*lm.numel()*response*(1+6*a.updates) if cw else 0),update_seconds=update_seconds,target_preparation_seconds=targetseconds,scoring_seconds=scoring,total_seconds=time.perf_counter()-rowstart)
          rows.append(row)
          with (a.output_dir/f'{label}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
          if (t+1)%20==0:print(label,t+1,'gain',sum(r['preupdate']['chain_tau']-r['frozen']['chain_tau'] for r in rows)/len(rows),flush=True)
          del outputs,loss,bt,target_prob
         lh.head.eval();final_dev=dev_score()
         result=dict(label=label,recipe=recipe,coefficients=[fw,cw],lr=lr,stream=kind,seed=a.seed,repeat=repeat,rows=rows,initial_dev=initial_dev,final_dev=final_dev,arm_seconds=time.perf_counter()-arm_start,mean_prequential_tau=sum(r['preupdate']['chain_tau'] for r in rows)/len(rows),mean_frozen_tau=sum(r['frozen']['chain_tau'] for r in rows)/len(rows),caveats=['Bounded-start greedy chain tau on cached train/development trajectories, no sealed tests or live serving.','Loss coefficients sum1.1 but gradient scales differ; symmetric LR tuning required.','Raw omitted components are null to preserve genuine feature-only/token-only compute.'])
         (a.output_dir/f'{label}.json').write_text(json.dumps(result,indent=2));print('ARM_DONE',label,result['mean_prequential_tau']-result['mean_frozen_tau'],flush=True)
         del opt;gc.collect();torch.cuda.empty_cache()
    print('ALL_DONE',time.perf_counter()-started,flush=True)


if __name__=='__main__':main()

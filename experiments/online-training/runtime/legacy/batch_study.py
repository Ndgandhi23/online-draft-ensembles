"""Delayed gradient accumulation study. See results/batch_study/PREREG.md."""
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


def accumulation_window(request, requests, batch_size):
    if batch_size < 1 or not 0 <= request < requests:
        raise ValueError('invalid accumulation window')
    start = (request // batch_size) * batch_size
    end = min(start + batch_size, requests)
    return start, end, end-start


def stream_items(kind, requests, pools):
    n=requests//3
    if kind=='return':
        domains=['math']*n+['sql']*n+['math']*(requests-2*n)
    elif kind=='alternating':
        domains=['math' if i%2==0 else 'sql' for i in range(requests)]
    elif kind=='stationary':
        domains=['math']*requests
    else:
        raise ValueError('unknown stream')
    counts=dict(math=0,sql=0);items=[]
    for domain in domains:
        if counts[domain]>=len(pools[domain]):raise ValueError('insufficient train cache')
        items.append(pools[domain][counts[domain]]);counts[domain]+=1
    return items


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--requests',type=int,default=60)
    ap.add_argument('--batches',default='1,4,12')
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--max-length',type=int,default=512)
    ap.add_argument('--starts',type=int,default=16)
    ap.add_argument('--dev-every',type=int,default=20)
    ap.add_argument('--lrs',default='3e-4,1e-3')
    ap.add_argument('--streams',default='return,alternating')
    ap.add_argument('--repeats',type=int,default=1)
    a=ap.parse_args()
    if min(a.requests,a.starts,a.dev_every,a.repeats)<1 or a.output_dir.exists():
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
    dev={d:candidates(s)[:2] for d,s in dict(math='math_dev11',sql='sql_dev11').items()}
    if any(len(items)!=2 for items in dev.values()):raise ValueError('insufficient dev prompts')
    devhash={prompt_hash(i) for items in dev.values() for i in items}
    pools={}
    for domain,split in dict(math='gsm_train11',sql='spider_train11').items():
        pools[domain]=[item for item in candidates(split) if prompt_hash(item) not in devhash]
        random.Random(a.seed).shuffle(pools[domain])
    streams={kind:stream_items(kind,a.requests,pools) for kind in a.streams.split(',')}
    items=sorted({i for stream in streams.values() for i in stream})
    sources=[Path(__file__),Path(__file__).with_name('optimizer_study.py'),Path(__file__).with_name('loss_study.py'),Path(__file__).with_name('rollout.py')]+[Path(e3.__file__).with_name(n) for n in ('e3_views.py','e6_sim.py','e11_lora.py','moe.py')]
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
      for batch_size in map(int,a.batches.split(',')):
       if batch_size<1:raise ValueError('positive batch size required')
       for lr in map(float,a.lrs.split(',')):
        for repeat in range(a.repeats):
         label=f'{kind}_batch{batch_size}_lr{lr:g}_repeat{repeat}'
         lh.load_state(0,initial);opt=fresh_optimizer(lh.params(0),lr);opt.zero_grad(set_to_none=True)
         rows=[];arm_start=time.perf_counter();commits=0
         for t,item in enumerate(stream):
          block_start,block_end,block_size=accumulation_window(t,len(stream),batch_size)
          torch.cuda.synchronize();rowstart=time.perf_counter();lh.head.eval();s0=time.perf_counter()
          served=score(item);devnow=dev_score() if t%a.dev_every==0 else None
          torch.cuda.synchronize();scoring=time.perf_counter()-s0
          lh.head.train();bt=e3.make_batch([item],['final'],{'final':1.0});context=bt['nxt'].numel();response=int(bt['mask'].sum())
          torch.cuda.synchronize();targetstart=time.perf_counter()
          with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
           target_prob=F.linear(bt['tgt'][bt['mask']].to(lm.dtype),lm).float().softmax(-1)
          torch.cuda.synchronize();targetseconds=time.perf_counter()-targetstart
          torch.cuda.synchronize();backward_start=time.perf_counter()
          with torch.autocast('cuda',dtype=torch.bfloat16):
           outputs=unroll(lh.head,bt,3,noise=False)
           loss,components=recipe_loss(outputs,bt['tgt'],lm,bt['mask'],'mix0.1',target_prob)
           scaled_loss=loss/block_size
          scaled_loss.backward()
          running_norm=torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in lh.params(0) if p.grad is not None]))
          if not torch.isfinite(running_norm):raise FloatingPointError('nonfinite accumulated gradient')
          torch.cuda.synchronize();backward_seconds=time.perf_counter()-backward_start
          commit=t+1==block_end
          commit_seconds=0.;gradient_norm=None
          prior_commits=commits
          if commit:
           torch.cuda.synchronize();commit_start=time.perf_counter()
           norm=torch.nn.utils.clip_grad_norm_(lh.params(0),.5)
           if not torch.isfinite(norm):raise FloatingPointError('nonfinite gradient')
           gradient_norm=float(norm);opt.step();opt.zero_grad(set_to_none=True);commits+=1
           torch.cuda.synchronize();commit_seconds=time.perf_counter()-commit_start
          state_steps=[int(v['step']) for v in opt.state.values()]
          row=dict(request=t,item=item,preupdate=served,frozen=frozen[f'{item[0]}:{item[1]}'],dev=devnow,
                   block_start=block_start,block_commit_request=block_end-1,block_size=block_size,gradient_delay_requests=block_end-1-t,
                   completed_optimizer_updates_before_score=prior_commits,optimizer_commit=commit,optimizer_state_steps=sorted(set(state_steps)),
                   loss=float(loss.detach()),raw_components=components,running_accumulated_gradient_norm=float(running_norm),commit_gradient_norm=gradient_norm,
                   clipped_commit=bool(gradient_norm is not None and gradient_norm>.5),context_tokens=context,response_tokens=response,
                   forward_backward_passes=1,recursive_context_tokens=context*3,
                   estimated_train_matmul_flops=3*(4*pbase+6*plora)*context+2*lm.numel()*response*7,
                   backward_seconds=backward_seconds,commit_seconds=commit_seconds,target_preparation_seconds=targetseconds,
                   scoring_seconds=scoring,total_seconds=time.perf_counter()-rowstart)
          rows.append(row)
          with (a.output_dir/f'{label}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
          if (t+1)%20==0:print(label,t+1,'gain',sum(r['preupdate']['chain_tau']-r['frozen']['chain_tau'] for r in rows)/len(rows),'commits',commits,flush=True)
          del outputs,loss,scaled_loss,bt,target_prob
         assert commits==(len(stream)+batch_size-1)//batch_size
         lh.head.eval();final_dev=dev_score()
         result=dict(label=label,batch_size=batch_size,lr=lr,stream=kind,seed=a.seed,repeat=repeat,rows=rows,optimizer_commits=commits,
                     initial_dev=initial_dev,final_dev=final_dev,arm_seconds=time.perf_counter()-arm_start,
                     mean_prequential_tau=sum(r['preupdate']['chain_tau'] for r in rows)/len(rows),mean_frozen_tau=sum(r['frozen']['chain_tau'] for r in rows)/len(rows),
                     caveats=['Cached teacher trajectory, bounded-start greedy chain tau; no sealed test or live serving.',
                              'Equal request-weight mean gradient per block; full contexts and one forward/backward per request.',
                              'Equal data work differs in optimizer updates and adaptation delay; LR tuning remains exploratory.'])
         (a.output_dir/f'{label}.json').write_text(json.dumps(result,indent=2));print('ARM_DONE',label,result['mean_prequential_tau']-result['mean_frozen_tau'],flush=True)
         del opt;gc.collect();torch.cuda.empty_cache()
    print('ALL_DONE',time.perf_counter()-started,flush=True)


if __name__=='__main__':main()

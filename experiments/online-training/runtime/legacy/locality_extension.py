"""Three-seed locality capacity extension; see locality_study/FOLLOWUP_DESIGN.md."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from replay_study import setup,digest

ROOT=Path(__file__).resolve().parent
GROUPS={'all8':['fc','q','k','v','o','gate','up','down'],
        'ffn':['gate','up','down'],'ffn_matched':['gate','up','down']}
RANKS={'all8':8,'ffn':8,'ffn_matched':16}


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
    import torch
    e3=setup();splits=['gsm_train11','code_train11','math_dev11','code_dev11']
    metas={s:e3.split(s).meta for s in splits}
    def prompt(item):
        s,i=item;m=metas[s];o=int(m['off'][i]);p=int(m['P'][i])
        return hashlib.sha256(m['tok'][o:o+p].long().numpy().tobytes()).hexdigest()
    pools={}
    for split,m in metas.items():
        ids=[i for i in range(len(m['len'])) if bool(m['exact'][i]) and 8<int(m['len'][i])<=a.max_length and int(m['lo'][i])<int(m['len'][i])-7 and int(m['hi'][i])>int(m['lo'][i])]
        random.Random(a.seed).shuffle(ids);pools[split]=[(split,i) for i in ids]
    dev=pools['math_dev11'][:4]+pools['code_dev11'][:4];devhash={prompt(x) for x in dev}
    for s in ['gsm_train11','code_train11']:
        seen=set();clean=[]
        for item in pools[s]:
            h=prompt(item)
            if h not in devhash and h not in seen:clean.append(item);seen.add(h)
        pools[s]=clean
    n=a.requests
    if n%6:raise ValueError('requests must divide by six')
    mi=pools['gsm_train11'][:2*n//3];ci=pools['code_train11'][:n//2]
    streams={'math_code_return':mi[:n//3]+ci[:n//3]+mi[n//3:2*n//3],
             'alternating':[v for pair in zip(mi[:n//2],ci[:n//2]) for v in pair]}
    if any(len(v)!=n for v in streams.values()):raise ValueError('insufficient records')
    manifest=dict(seed=a.seed,requests=n,max_length=a.max_length,horizon=3,steps_per_request=2,
        rank=8,ranks=RANKS,lrs=[1e-4],groups=GROUPS,checkpoint='T1k12',max_starts=32,
        optimizer='persistent AdamW; never reset within stream',streams=streams,dev=dev,
        prompt_sha256={s:[prompt(x) for x in v] for s,v in streams.items()},dev_prompt_sha256=[prompt(x) for x in dev],
        source_sha256={p.name:digest(p) for p in [Path(__file__),ROOT/'replay_study.py',ROOT/'rollout.py',ROOT/'locality_study.py']},
        metadata_sha256={s:digest(Path(e3.VIEWS)/(s+'_meta.pt')) for s in splits},command=sys.argv)
    a.manifest.parent.mkdir(parents=True,exist_ok=True)
    with a.manifest.open('x') as f:json.dump(manifest,f,indent=2)
    print(a.manifest,flush=True)


def run(a):
    import torch
    from rollout import unroll,objective
    e3=setup()
    from e11_lora import LoraHead,load_trunk
    import e6_sim as sim
    m=json.loads(a.manifest.read_text())
    for name,h in m['source_sha256'].items():
        if digest(ROOT/name)!=h:raise ValueError('source changed '+name)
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
    summaries=[]
    for stream,items in m['streams'].items():
        frozen=None
        configs=[('frozen',0)]+[(g,lr) for lr in m['lrs'] for g in GROUPS]
        for group,lr in configs:
            torch.manual_seed(m['seed'])
            lh=LoraHead(load_trunk('T1k12'),r=(m['ranks'][group] if group!='frozen' else 8),K=1,seed=m['seed']);lh.set_active(0);lh.head.eval()
            params=select_parameters(lh,group if group!='frozen' else 'all8')
            opt=torch.optim.AdamW(params,lr=lr,betas=(.9,.95),weight_decay=0)
            rows=[]
            for step,item in enumerate(items):
                pre=score(lh,item)
                if step==0 and frozen is not None:assert pre==frozen[0]
                updates=[]
                if group!='frozen':
                    bt=e3.make_batch([tuple(item)],['final'],{'final':1.0})
                    valid=torch.ones_like(bt['mask'])
                    for _ in range(m['steps_per_request']):
                        opt.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter()
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            out=unroll(lh.head,bt,m['horizon'],noise=False)
                            loss,_=objective(out,bt['tgt'],lm,bt['mask'],valid=valid,mode='uniform')
                        loss.backward();gn=torch.nn.utils.clip_grad_norm_(params,.5)
                        if not torch.isfinite(gn):raise FloatingPointError('gradient nonfinite')
                        opt.step();torch.cuda.synchronize()
                        updates.append(dict(loss=float(loss.detach()),grad_norm=float(gn),update_seconds=time.perf_counter()-start,
                            context_tokens=bt['nxt'].numel(),recursive_context_tokens=bt['nxt'].numel()*m['horizon'],response_tokens=int(bt['mask'].sum())))
                        del out,loss
                    del bt
                rows.append(dict(step=step,item=item,preupdate=pre,updates=updates))
                if step%20==0:print(stream,group,lr,step,pre['tau_chain'],flush=True)
            if group=='frozen':frozen=[r['preupdate'] for r in rows]
            dev=[dict(item=x,score=score(lh,x)) for x in m['dev']]
            result=dict(stream=stream,group=group,lr=lr,trainable_parameters=sum(p.numel() for p in params) if group!='frozen' else 0,
                optimizer=m['optimizer'],rows=rows,final_dev=dev)
            name=f'{stream}_{group}_lr{lr:g}'
            with (a.output/(name+'.json')).open('x') as f:json.dump(result,f,indent=2)
            updates=[u for r in rows for u in r['updates']]
            summary=dict(stream=stream,group=group,lr=lr,trainable_parameters=result['trainable_parameters'],
                mean_tau=sum(r['preupdate']['tau_chain'] for r in rows)/len(rows),
                mean_top1=sum(r['preupdate']['top1'] for r in rows)/len(rows),
                update_seconds=sum(u['update_seconds'] for u in updates),
                median_warm_update_seconds=sorted(u['update_seconds'] for u in updates[10:])[len(updates[10:])//2] if len(updates)>10 else None,
                context_tokens=sum(u['context_tokens'] for u in updates),optimizer_steps=len(updates))
            summaries.append(summary);print('COMPLETE',summary,flush=True)
            torch.save(dict(lora=lh.get_state(0),optimizer=opt.state_dict()),a.output/(name+'_state.pt'))
            del lh,opt;gc.collect();torch.cuda.empty_cache()
            with (a.output/'summary.json').open('w') as f:json.dump(dict(manifest_sha256=digest(a.manifest),command=sys.argv,device=torch.cuda.get_device_name(),results=summaries),f,indent=2)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path)
    ap.add_argument('--seed',type=int,default=31);ap.add_argument('--requests',type=int,default=120);ap.add_argument('--max-length',type=int,default=256)
    a=ap.parse_args()
    if a.prepare:prepare(a)
    else:
        if a.output is None:raise ValueError('output required')
        run(a)


if __name__=='__main__':main()

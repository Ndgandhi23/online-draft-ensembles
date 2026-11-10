"""Fixed padded-work sequence replay study. See replay_study/DESIGN.md."""
import argparse
from collections import deque
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent


class SequenceMemory:
    def __init__(self, seed, recent=16, reservoir=64):
        self.rng = random.Random(seed)
        self.recent = deque(maxlen=recent)
        self.reservoir = []
        self.capacity = reservoir
        self.seen = 0

    def ingest(self, item, step):
        if self.recent and step <= self.recent[-1][1]:
            raise ValueError('nonchronological insertion')
        record = (tuple(item), step)
        self.recent.append(record)
        self.seen += 1
        if len(self.reservoir) < self.capacity:
            self.reservoir.append(record)
        elif self.capacity:
            index = self.rng.randrange(self.seen)
            if index < self.capacity: self.reservoir[index] = record

    def sample(self, before_step, scale=None):
        pools = [[r for r in p if r[1] < before_step] for p in (self.recent, self.reservoir)]
        available = [p for p in pools if p]
        if not available: return None
        pool = self.rng.choice(available)
        newest = max(r[1] for r in pool)
        weights = None if scale is None else [math.exp((r[1]-newest)/scale) for r in pool]
        return self.rng.choices(pool, weights=weights, k=1)[0]


def pad_batch(batch, tokens):
    import torch
    import torch.nn.functional as F
    n = batch['nxt'].shape[1]
    if n > tokens: raise ValueError('context exceeds fixed envelope')
    out = dict(batch)
    out['feats'] = {k:F.pad(v,(0,0,0,tokens-n)) for k,v in batch['feats'].items()}
    out['tgt'] = F.pad(batch['tgt'], (0,0,0,tokens-n))
    out['nxt'] = F.pad(batch['nxt'], (0,tokens-n))
    out['mask'] = F.pad(batch['mask'], (0,tokens-n))
    out['valid'] = torch.arange(tokens, device=batch['nxt'].device)[None] < n
    return out


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup():
    sys.path.insert(0,str(ROOT.parent/'MoEficationSetUp/code'))
    import e3_views as e3
    return e3


def prepare(a):
    e3 = setup()
    splits = ['gsm_train11','code_train11','math_dev11','code_dev11']
    candidates = {}
    for split in splits:
        m=e3.split(split).meta
        ids=[i for i in range(len(m['len'])) if bool(m['exact'][i]) and 8<int(m['len'][i])<=a.max_length and int(m['lo'][i])<int(m['len'][i])-7 and int(m['hi'][i])>int(m['lo'][i])]
        random.Random(a.seed).shuffle(ids)
        candidates[split]=[(split,i) for i in ids]
    n=a.requests
    if n%6: raise ValueError('requests must divide by six')
    math_items=candidates['gsm_train11'][:2*n//3]
    code_items=candidates['code_train11'][:n//2]
    blocked=math_items[:n//3]+code_items[:n//3]+math_items[n//3:2*n//3]
    alternating=[v for pair in zip(math_items[:n//2],code_items[:n//2]) for v in pair]
    if len(blocked)!=n or len(alternating)!=n: raise ValueError('insufficient records')
    manifest=dict(seed=a.seed, requests=n,max_length=a.max_length,horizon=3,steps_per_request=2,
                  age_scale=8,recent_capacity=16,reservoir_capacity=64,lr=1e-4,rank=8,max_starts=8,
                  checkpoint='T1k12',streams={'math_code_return':blocked,'alternating':alternating},
                  dev=candidates['math_dev11'][:4]+candidates['code_dev11'][:4],
                  metadata_sha256={s:digest(Path(e3.VIEWS)/(s+'_meta.pt')) for s in splits},
                  source_sha256={p.name:digest(p) for p in [Path(__file__),ROOT/'rollout.py']},
                  command_prepare=sys.argv)
    a.manifest.parent.mkdir(parents=True,exist_ok=True)
    with a.manifest.open('x') as f: json.dump(manifest,f,indent=2)
    print(a.manifest,flush=True)


def run(a):
    import torch
    import torch.nn.functional as F
    from rollout import unroll, objective, estimated_flops
    from e11_lora import LoraHead,load_trunk
    import e6_sim as sim
    e3=setup()
    manifest=json.loads(a.manifest.read_text())
    for name,expected in manifest['source_sha256'].items():
        if digest(ROOT/name)!=expected: raise ValueError('source changed after manifest freeze: '+name)
    if a.output.exists(): raise ValueError('fresh output required')
    a.output.mkdir(parents=True)
    (a.output/'manifest.json').write_text(a.manifest.read_text())
    lm=torch.load(Path(e3.CACHE)/'lm_head.pt',map_location='cuda',weights_only=True).float()
    max_tokens=manifest['max_length']-1
    horizon=manifest['horizon']
    @torch.no_grad()
    def score(lh,item):
        lh.set_active(-1)
        lh.merge(0)
        try:
            split,index=item
            sp=e3.split(split)
            data=sim.seq_data(sp.meta,sp.layer('final'),index,1)
            if data is None: raise ValueError('no score starts')
            f,tk,js,teach=data
            choose=torch.linspace(0,len(js)-1,min(len(js),manifest['max_starts']),device='cuda').long()
            js,teach=js[choose],teach[choose]
            pref=sim.prefix(lh.head,f[:-1],tk[1:])
            ids=sim.run_chain(lh.head,lm,pref,js,teach)
            accepts=(ids[:,:,0]==teach).long().cumprod(1).sum(1)
            tau=1+accepts.float().mean()
            return dict(tau_chain=float(tau),top1=float((ids[:,0,0]==teach[:,0]).float().mean()),
                        starts=js.cpu().tolist(),accepted=accepts.cpu().tolist(),nstarts=len(js))
        finally:
            lh.unmerge()
            lh.set_active(0)
    def get_batch(item): return e3.make_batch([tuple(item)],['final'],{'final':1.0})
    results=[]
    for stream_name,items in manifest['streams'].items():
        frozen_scores=None
        for arm in ['frozen','current_only','uniform_replay','age_replay']:
            torch.manual_seed(manifest['seed'])
            lh=LoraHead(load_trunk('T1k12'),r=manifest['rank'],K=1,seed=manifest['seed'])
            lh.set_active(0);lh.head.eval()
            opt=torch.optim.AdamW(lh.params(0),lr=manifest['lr'],betas=(.9,.95),weight_decay=0)
            memory=SequenceMemory(manifest['seed'],manifest['recent_capacity'],manifest['reservoir_capacity'])
            rows=[]
            for step,item in enumerate(items):
                torch.cuda.synchronize();start=time.perf_counter()
                served=score(lh,item)
                if step==0 and frozen_scores is not None:
                    assert served==frozen_scores[0]
                selected=[];train_records=[]
                if arm!='frozen':
                    prior=memory.sample(step,manifest['age_scale'] if arm=='age_replay' else None) if arm.endswith('replay') else None
                    update_items=[tuple(item),prior[0] if prior else tuple(item)]
                    for source in update_items:
                        raw=get_batch(source)
                        valid_tokens=raw['nxt'].numel()
                        bt=pad_batch(raw,max_tokens)
                        opt.zero_grad(set_to_none=True)
                        torch.cuda.synchronize();t0=time.perf_counter()
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            outs=unroll(lh.head,bt,horizon,noise=False)
                            loss,_=objective(outs,bt['tgt'],lm,bt['mask'],valid=bt['valid'],mode='uniform')
                        loss.backward()
                        gn=torch.nn.utils.clip_grad_norm_(lh.params(0),.5)
                        if not torch.isfinite(gn): raise FloatingPointError('gradient nonfinite')
                        opt.step();torch.cuda.synchronize()
                        train_records.append(dict(item=source,loss=float(loss.detach()),grad_norm=float(gn),
                            valid_context_tokens=valid_tokens,padded_context_tokens=max_tokens,
                            recursive_context_tokens=max_tokens*horizon,response_tokens=int(bt['mask'].sum()),
                            estimated_matmul_flops=estimated_flops(lh.n_base_params(),lm.numel(),max_tokens,int(bt['mask'].sum()),horizon),
                            update_seconds=time.perf_counter()-t0))
                        selected.append(source)
                        del outs,loss,bt,raw
                # Causal admission only after scoring and both optimizer updates.
                memory.ingest(item,step)
                rows.append(dict(step=step,item=item,preupdate=served,updates=train_records,
                    replay_age=(step-prior[1]) if arm.endswith('replay') and prior else None,
                    distinct_update_sequences=len(set(selected)),seconds=time.perf_counter()-start))
                if step%10==0: print(stream_name,arm,step,served['tau_chain'],flush=True)
            if arm=='frozen': frozen_scores=[r['preupdate'] for r in rows]
            final_dev=[dict(item=item,score=score(lh,item)) for item in manifest['dev']]
            arm_result=dict(stream=stream_name,arm=arm,rows=rows,final_dev=final_dev)
            with (a.output/f'{stream_name}_{arm}.json').open('x') as f:json.dump(arm_result,f,indent=2)
            if arm!='frozen':
                torch.save(dict(lora=lh.get_state(0),optimizer=opt.state_dict(),steps=2*len(items)),a.output/f'{stream_name}_{arm}_state.pt')
            results.append(arm_result)
            print('COMPLETE',stream_name,arm,sum(r['preupdate']['tau_chain'] for r in rows)/len(rows),flush=True)
            del lh,opt;gc.collect();torch.cuda.empty_cache()
    with (a.output/'summary.json').open('x') as f:
        json.dump(dict(manifest_sha256=digest(a.manifest),source_sha256=manifest['source_sha256'],
            device=torch.cuda.get_device_name(),command=sys.argv,results=[dict(stream=r['stream'],arm=r['arm'],
             mean_tau=sum(x['preupdate']['tau_chain'] for x in r['rows'])/len(r['rows']),
             mean_top1=sum(x['preupdate']['top1'] for x in r['rows'])/len(r['rows']),
             padded_tokens=sum(u['padded_context_tokens'] for x in r['rows'] for u in x['updates']),
             update_seconds=sum(u['update_seconds'] for x in r['rows'] for u in x['updates'])) for r in results]),f,indent=2)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--seed',type=int,default=31)
    ap.add_argument('--requests',type=int,default=30)
    ap.add_argument('--max-length',type=int,default=256)
    a=ap.parse_args()
    if a.prepare:prepare(a)
    else:
        setup()
        if a.output is None: raise ValueError('output required')
        run(a)


if __name__=='__main__':main()

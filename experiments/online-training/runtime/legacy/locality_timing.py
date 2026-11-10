"""Alternating-order paired update timing on fresh locality model states."""
import argparse
import json
from pathlib import Path
import statistics
import time
from locality_study import select_parameters
from replay_study import setup,digest


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise ValueError('fresh output required')
    import torch
    from rollout import unroll,objective
    e3=setup()
    from e11_lora import LoraHead,load_trunk
    m=json.loads(a.manifest.read_text());seed=m['seed']
    states={}
    lm=torch.load(Path(e3.CACHE)/'lm_head.pt',map_location='cuda',weights_only=True).float()
    for group in ['all8','ffn']:
        torch.manual_seed(seed);lh=LoraHead(load_trunk('T1k12'),r=8,K=1,seed=seed);lh.set_active(0);lh.head.eval()
        params=select_parameters(lh,group)
        states[group]=(lh,params,torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),weight_decay=0))
    # Same base and selected initial low-rank parameters, fresh states, no prior run.
    for name in ['gate','up','down']:
        assert torch.equal(states['all8'][0].lins[name].base.weight,states['ffn'][0].lins[name].base.weight)
        assert torch.equal(states['all8'][0].lins[name].A[0],states['ffn'][0].lins[name].A[0])
        assert torch.equal(states['all8'][0].lins[name].B[0],states['ffn'][0].lins[name].B[0])
    items=m['streams']['alternating'];records=[]
    for pair in range(80):
        item=items[(pair//2)%len(items)]
        bt=e3.make_batch([tuple(item)],['final'],{'final':1.0});valid=torch.ones_like(bt['mask'])
        order=['all8','ffn'] if pair%2==0 else ['ffn','all8']
        row=dict(pair=pair,warmup=pair<20,item=item,order=order,timings={})
        for group in order:
            lh,params,opt=states[group];opt.zero_grad(set_to_none=True)
            events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
            torch.cuda.synchronize();start=time.perf_counter();events[0].record()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=unroll(lh.head,bt,3,noise=False);loss,_=objective(out,bt['tgt'],lm,bt['mask'],valid=valid,mode='uniform')
            events[1].record();loss.backward();events[2].record()
            gn=torch.nn.utils.clip_grad_norm_(params,.5)
            if not torch.isfinite(gn):raise FloatingPointError('gradient')
            opt.step();events[3].record();torch.cuda.synchronize()
            row['timings'][group]=dict(total_wall_seconds=time.perf_counter()-start,
                forward_ms=events[0].elapsed_time(events[1]),backward_ms=events[1].elapsed_time(events[2]),
                clip_optimizer_ms=events[2].elapsed_time(events[3]),loss=float(loss.detach()),context_tokens=bt['nxt'].numel())
            del out,loss
        records.append(row)
        if pair%20==0:print('PAIR',pair,row['timings'],flush=True)
    timed=records[20:];summary={}
    for group in states:
        summary[group]={key:statistics.median(r['timings'][group][key] for r in timed) for key in ['total_wall_seconds','forward_ms','backward_ms','clip_optimizer_ms']}
    ratio=summary['ffn']['total_wall_seconds']/summary['all8']['total_wall_seconds']
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(dict(seed=seed,warmup_pairs=20,timed_pairs=60,source_sha256={Path(__file__).name:digest(__file__),'locality_study.py':digest(Path(__file__).with_name('locality_study.py'))},manifest_sha256=digest(a.manifest),
        device=torch.cuda.get_device_name(),summary=summary,ffn_over_all8_wall_ratio=ratio,median_pair_ratio=statistics.median(r['timings']['ffn']['total_wall_seconds']/r['timings']['all8']['total_wall_seconds'] for r in timed),records=records),f,indent=2)
    print('SUMMARY',summary,'FFN/all8',ratio,flush=True)


if __name__=='__main__':main()

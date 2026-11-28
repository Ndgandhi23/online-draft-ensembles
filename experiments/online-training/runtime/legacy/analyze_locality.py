"""Independent paired analysis of saved locality extension development records."""
import argparse,json
from pathlib import Path
from paired_bootstrap import paired_block_ci


def align_differences(candidate,baseline):
    cr,br=candidate['rows'],baseline['rows']
    if len(cr)!=len(br):raise ValueError('request count mismatch')
    dif=[]
    for c,b in zip(cr,br):
        if c['item']!=b['item'] or c['step']!=b['step']:
            raise ValueError('unaligned request ids')
        cs,bs=c['preupdate'],b['preupdate']
        if cs['starts']!=bs['starts'] or cs['nstarts']!=bs['nstarts'] or cs['nstarts']<1:
            raise ValueError('unaligned simulator starts')
        # Independently reconstruct tau from persisted accepted-prefix counts.
        for s in [cs,bs]:
            tau=1+sum(s['accepted'])/s['nstarts']
            if abs(tau-s['tau_chain'])>1e-6:raise ValueError('tau reconstruction mismatch')
        dif.append(cs['tau_chain']-bs['tau_chain'])
    return dif


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',default='31,47,73');a=p.parse_args()
    if a.output.exists():raise ValueError('fresh output required')
    seeds=list(map(int,a.seeds.split(',')));result={}
    for stream in ['math_code_return','alternating']:
        result[stream]={}
        for candidate in ['ffn','ffn_matched']:
            ds=[]
            for seed in seeds:
                root=a.root/f'extension_s{seed}'
                c=json.loads((root/f'{stream}_{candidate}_lr0.0001.json').read_text())
                b=json.loads((root/f'{stream}_all8_lr0.0001.json').read_text())
                ds.append(align_differences(c,b))
            n=len(ds[0]);segments=[n//3,n//3,n-2*(n//3)] if stream=='math_code_return' else [n]
            result[stream][candidate]=dict(seeds=seeds,differences_by_seed=ds,
                block_sensitivity={str(k):paired_block_ci(ds,block_length=k,segments=segments) for k in [5,10,20]},
                segment_mean_differences_by_seed=[[sum(row[sum(segments[:i]):sum(segments[:i+1])])/size for i,size in enumerate(segments)] for row in ds])
    a.output.write_text(json.dumps(dict(results=result,caveats=[
        'Exploratory reused development streams, not sealed confirmation.',
        'Streams overlap prompts; report schedule intervals separately, never pool as independent evidence.',
        'Three seeds weakly identify between-seed variability; overlapping simulator starts are not independent observations.',
        'Rank16 matches parameter count but changes optimization geometry/alpha scaling; not pure locality isolation.',
        'Cached chain tau intervals do not establish live serving benefit.']),indent=2))


if __name__=='__main__':main()

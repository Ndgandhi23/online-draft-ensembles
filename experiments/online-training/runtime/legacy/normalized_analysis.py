"""Fixed-lag exploratory drift/next-prequential association; no causal inference."""
import argparse
import json
import math
from pathlib import Path
import statistics


def pearson(x,y):
    if len(x)<2:return None
    mx,my=statistics.mean(x),statistics.mean(y)
    xx=sum((a-mx)**2 for a in x);yy=sum((b-my)**2 for b in y)
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/math.sqrt(xx*yy) if xx and yy else None


def ranks(values):
    order=sorted(range(len(values)),key=values.__getitem__);result=[0.0]*len(values);i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]:j+=1
        for k in range(i,j):result[order[k]]=(i+j-1)/2
        i=j
    return result


def lag_pairs(candidate,baseline,segment=20):
    a,b=candidate['rows'],baseline['rows']
    if len(a)!=len(b):raise ValueError('length mismatch')
    for x,y in zip(a,b):
        if x['item']!=y['item'] or x['preupdate']['starts']!=y['preupdate']['starts']:
            raise ValueError('unpaired requests/starts')
    pairs=[]
    for i in range(len(a)-1):
        da=a[i]['current_output_kl_before_to_after_final_depth'] or 0
        db=b[i]['current_output_kl_before_to_after_final_depth'] or 0
        pairs.append(dict(update_request=i,next_request=i+1,crosses_boundary=(i+1)%segment==0,
            current_item=a[i]['item'],next_item=a[i+1]['item'],
            output_drift_difference=da-db,
            next_preupdate_tau_difference=a[i+1]['preupdate']['tau_chain']-b[i+1]['preupdate']['tau_chain']))
    return pairs


def summarize(pairs):
    x=[p['output_drift_difference'] for p in pairs];y=[p['next_preupdate_tau_difference'] for p in pairs]
    return dict(n=len(x),pearson=pearson(x,y),spearman=pearson(ranks(x),ranks(y)),
        mean_drift_difference=statistics.mean(x),mean_next_tau_difference=statistics.mean(y))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent/'normalized_study'
    ap.add_argument('--normal-dir',type=Path,default=root/'pilot_s0');ap.add_argument('--bad-dir',type=Path,default=root/'bad4_s0');ap.add_argument('--output',type=Path,default=root/'lag_associations.json')
    a=ap.parse_args();results={}
    for stream in ['math_code_return','math_sql_return']:
        arms={f'eta{eta:g}_k{k}':json.loads((a.normal_dir/f'{stream}_eta{eta:g}_u{k}.json').read_text()) for eta in [3e-4,6e-4] for k in [1,2,4]}
        arms['frozen']=json.loads((a.normal_dir/f'{stream}_eta0_u0.json').read_text())
        arms['bad4']=json.loads((a.bad_dir/f'{stream}_eta0.0012_u4.json').read_text())
        comparisons=[(name,'frozen') for name in arms if name!='frozen']
        comparisons += [(f'eta{eta:g}_k{k}',f'eta{eta:g}_k1') for eta in [3e-4,6e-4] for k in [2,4]]
        comparisons += [('eta0.0006_k2','eta0.0003_k1'),('bad4','eta0.0006_k2'),('bad4','eta0.0003_k1')]
        results[stream]={}
        for candidate,base in comparisons:
            pairs=lag_pairs(arms[candidate],arms[base]);within=[p for p in pairs if not p['crosses_boundary']]
            results[stream][candidate+'_minus_'+base]=dict(all_lags=summarize(pairs),within_segments=summarize(within),pairs=pairs)
    with a.output.open('x') as f:json.dump(dict(lag=1,results=results,caveats=['Exploratory only; repeated one-seed development.',
        'Serial model histories and current/next request difficulty confound association.',
        'Shared math prompts mean streams are not independent replications.',
        'No iid p-values, causal inference, equivalence or trust-region proof.']),f,indent=2)
    for stream,r in results.items():
        for name in ['eta0.0003_k4_minus_eta0.0003_k1','eta0.0006_k4_minus_eta0.0006_k1','bad4_minus_eta0.0006_k2']:
            print(stream,name,r[name]['within_segments'])


if __name__=='__main__':main()

"""Predeclared paired hierarchical block analysis; no configuration tuning."""
import argparse
import json
from pathlib import Path
import numpy as np


def paired_block_bootstrap(differences,output_cost,head_cost,resamples=10000,seed=20261110):
    """Arrays [3seeds,2streams,120requests]. Shared stream block draws preserve math dependence."""
    if differences.shape!=output_cost.shape or differences.shape!=head_cost.shape:
        raise ValueError('paired arrays must have identical shapes')
    nseed,nstream,nrequest=differences.shape
    if nstream!=2 or nrequest!=120:raise ValueError('locked two120requeststream design required')
    arrays=[x.reshape(nseed,2,3,4,10).mean(-1) for x in (differences,output_cost,head_cost)]
    rng=np.random.default_rng(seed);quality=[];cost=[]
    for _ in range(resamples):
        chosen_seeds=rng.integers(0,nseed,nseed)
        totals=np.zeros(3)
        for selected in chosen_seeds:
            for segment in range(3):
                blocks=rng.integers(0,4,4)
                # Same block indices for both streams and all paired metrics.
                for index,array in enumerate(arrays):totals[index]+=array[selected,:,segment,blocks].mean()
        quality.append(totals[0]/(nseed*3))
        cost.append(totals[1]/totals[2])
    return dict(quality_ci95=np.quantile(quality,[.025,.975]).tolist(),cost_ratio_ci95=np.quantile(cost,[.025,.975]).tolist(),resamples=resamples,seed=seed)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise ValueError('fresh summary path required')
    paired=[];quality=[];outcost=[];headcost=[];head2diff=[]
    for seed in (17,41,83):
        q=[];o=[];h=[];h2=[]
        for stream in ('mathsql','mathcode'):
            results={arm:json.loads((a.root/f'seed{seed}'/f'{stream}_{arm}_seed{seed}.json').read_text()) for arm in ('output4','head1','head2')}
            for result in results.values():
                if len(result['rows'])!=120:raise ValueError('incomplete confirmation arm')
            rows={arm:result['rows'] for arm,result in results.items()}
            for index in range(120):
                items=[rows[arm][index]['item'] for arm in rows];starts=[rows[arm][index]['preupdate']['start_positions'] for arm in rows]
                if items.count(items[0])!=3 or starts.count(starts[0])!=3:raise ValueError('unpaired stream/starts')
            delta=np.array([x['preupdate']['chain_tau']-y['preupdate']['chain_tau'] for x,y in zip(rows['output4'],rows['head1'])])
            delta2=np.array([x['preupdate']['chain_tau']-y['preupdate']['chain_tau'] for x,y in zip(rows['output4'],rows['head2'])])
            costs={arm:np.array([row['mandatory_update_administration_seconds']+results[arm]['initial_materialization_seconds']/120 for row in rs]) for arm,rs in rows.items()}
            q.append(delta);h2.append(delta2);o.append(costs['output4']);h.append(costs['head1'])
            paired.append(dict(seed=seed,stream=stream,output_minus_head1_tau=float(delta.mean()),output_minus_head2_tau=float(delta2.mean()),output_mandatory_seconds=float(costs['output4'].sum()),head1_mandatory_seconds=float(costs['head1'].sum()),head2_mandatory_seconds=float(costs['head2'].sum()),output_head1_cost_ratio=float(costs['output4'].sum()/costs['head1'].sum())))
        quality.append(q);head2diff.append(h2);outcost.append(o);headcost.append(h)
    quality=np.array(quality);outcost=np.array(outcost);headcost=np.array(headcost)
    bootstrap=paired_block_bootstrap(quality,outcost,headcost)
    quality_point=float(quality.mean());ratio=float(outcost.sum()/headcost.sum())
    result=dict(paired_seed_streams=paired,macro_output_minus_head1_tau=quality_point,macro_output_minus_head2_tau=float(np.array(head2diff).mean()),mandatory_output_head1_cost_ratio=ratio,**bootstrap,
                noninferiority_margin=-.02,noninferiority_pass=bootstrap['quality_ci95'][0]>-.02,cost_reduction_required=.15,cost_point_gate_pass=ratio<=.85,
                joint_point_gate_pass=bootstrap['quality_ci95'][0]>-.02 and ratio<=.85,
                interpretation='Fresh-development confirmation with3seedclusters,2fixedregimes,sharedmathprompts; nosealedtest,no equivalencewithouttheprespecifiedCIgate,nolive servingthroughputclaim.')
    with a.output.open('x') as out:json.dump(result,out,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

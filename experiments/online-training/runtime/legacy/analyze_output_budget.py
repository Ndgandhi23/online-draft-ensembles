"""Independent cost/accounting and paired development checks of output dose pilot."""
import argparse,json,math
from pathlib import Path
from paired_bootstrap import paired_block_ci


COSTS=['context_preparation_seconds','target_preparation_seconds','frozen_feature_seconds',
       'base_logit_preparation_seconds','backward_seconds','optimizer_seconds','postupdate_materialization_seconds']


def audit_rows(data):
    for i,r in enumerate(data['rows']):
        total=sum(r[k] for k in COSTS)
        if any(r[k]<0 or not math.isfinite(r[k]) for k in COSTS):raise ValueError('invalid cost')
        if abs(total-r['mandatory_update_administration_seconds'])>1e-9:raise ValueError('omitted mandatory cost')
        if r['request']!=i or r['served_model_version']!=i or r['materialized_model_version']!=i+1:
            raise ValueError('version/order mismatch')
        s=r['preupdate']
        if s['start_count']<1 or len(s['start_positions'])!=s['start_count']:raise ValueError('invalid starts')
    return data['initial_materialization_seconds']+sum(r['mandatory_update_administration_seconds'] for r in data['rows'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('fresh output required')
    reports={}
    for stream in ['mathsql','mathcode']:
        out=json.loads((a.root/f'{stream}_lowrank_steps4_lr0.001.json').read_text())
        head=json.loads((a.root/f'{stream}_head_steps1_lr0.0003.json').read_text())
        oc,hc=audit_rows(out),audit_rows(head);ds=[]
        if len(out['rows'])!=len(head['rows']):raise ValueError('row length mismatch')
        for o,h in zip(out['rows'],head['rows']):
            if o['item']!=h['item'] or o['preupdate']['start_positions']!=h['preupdate']['start_positions']:
                raise ValueError('unaligned prompts or starts')
            ds.append(o['preupdate']['chain_tau']-h['preupdate']['chain_tau'])
        n=len(ds);segments=[n//3,n//3,n-2*(n//3)]
        reports[stream]=dict(mandatory_seconds=dict(output=oc,head1=hc),cost_ratio=oc/hc,
            paired_delta_by_request=ds,intervals={str(k):paired_block_ci([ds],segments=segments,block_length=k) for k in [5,10,20]})
    a.output.write_text(json.dumps(dict(reports=reports,caveats=[
        'One selected development seed; intervals condition on this stream/selection and do not establish population uncertainty.',
        'Schedules share math prompts; separate stream intervals must not be combined as independent replications.',
        'Costs include initialization and all seven update-administration components; no live teacher acquisition or full serving throughput.']),indent=2))


if __name__=='__main__':main()

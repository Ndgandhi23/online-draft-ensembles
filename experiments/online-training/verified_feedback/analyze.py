"""Independent receipt/selection audit of the fixed verified-feedback pilot."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

PHASES=['input_preparation_seconds','serving_seconds','batch_materialization_seconds','buffer_bookkeeping_seconds','update_seconds','deployment_seconds','checkpoint_seconds']


def audit(data):
    if not data['passed'] or not data['correctness_passed']:raise ValueError('study not successfully complete')
    assert data['target_parameter_initial_sha256']==data['target_parameter_final_sha256']
    manifest=data['manifest'];n=len(manifest['prompts']);refs={r['prompt_id']:r['tokens'] for r in data['reference_precompute']['rows']}
    summary=[];by_rep=[]
    for rep in data['replicas']:
        arms={a['arm']:a for a in rep['arms']};by_rep.append(arms)
        assert set(arms)=={'frozen','every1','latest','hard'}
        for name,arm in arms.items():
            assert len(arm['rows'])==n and arm['optimizer_fresh']
            chosen=[];total_context=0
            for i,row in enumerate(arm['rows']):
                assert row['request']==i and row['prompt_id']==manifest['prompts'][i]['id']
                assert row['token_ids']==refs[row['prompt_id']]
                assert row['useful_tokens']==len(row['token_ids'])<=manifest['tokens']
                assert row['verification_calls']>=1
                assert math.isclose(row['feedback_score'],float(Fraction(row['useful_tokens'],row['verification_calls'])),abs_tol=1e-12)
                assert math.isclose(row['method_seconds'],sum(row[p] for p in PHASES),abs_tol=1e-8)
                selected=None
                if name!='frozen':
                    assert row['labels_exact'] and row['all_required_positions_available'] and row['host_feature_transfer_bytes']==0
                    if name=='every1':selected=i;pre_updates=i;post_updates=i+1;before=1;after=0
                    else:
                        pre_updates=i//4;post_updates=(i+1)//4;before=i%4+1;after=0 if i%4==3 else before
                        if i%4==3:
                            block=range(i-3,i+1)
                            selected=i if name=='latest' else min(block,key=lambda j:(Fraction(arm['rows'][j]['useful_tokens'],arm['rows'][j]['verification_calls']),j))
                    assert row['served_version']==pre_updates and row['optimizer_updates_completed']==post_updates
                    assert row['selected_request']==selected
                    assert row['buffer_records_before_update']==before and row['buffer_records_after_update']==after
                    if not after:assert row['buffer_storage_bytes_after_update']==0
                    if selected is not None:
                        chosen.append((i,selected));s=arm['rows'][selected];total_context+=s['prompt_tokens']+s['useful_tokens']-1
                    assert (row['checkpoint_seconds']>0)==(i==n-1)
            assert [(r['after_request'],r['selected_request']) for r in arm['selected_requests']]==chosen
            expected=n if name=='every1' else n//4 if name in ['latest','hard'] else 0
            assert arm['updates']==expected
            total=arm['adaptive_setup_seconds']+arm['initial_deployment_seconds']+sum(r['method_seconds'] for r in arm['rows'])
            assert math.isclose(total,arm['method_seconds'],abs_tol=1e-8)
            summary.append(dict(replica=rep['index'],arm=name,useful_tokens=arm['useful_tokens'],method_seconds=total,
                tokens_per_second=arm['tokens_per_second'],updates=arm['updates'],training_context_tokens=total_context,
                phases={p:sum(r[p] for r in arm['rows']) for p in PHASES},adaptive_setup_seconds=arm['adaptive_setup_seconds'],
                initial_deployment_seconds=arm['initial_deployment_seconds'],
                max_buffer_storage_bytes=max(r.get('buffer_storage_bytes_before_update',0) for r in arm['rows']),
                capture_host_seconds=sum(r.get('capture_host_seconds',0) for r in arm['rows']),selected_requests=arm['selected_requests']))
        assert [r['buffer_storage_bytes_before_update'] for r in arms['latest']['rows']]==[r['buffer_storage_bytes_before_update'] for r in arms['hard']['rows']]
        assert len({a['initial_lora_sha256'] for a in arms.values()})==1
    trajectory=True if len(by_rep)==2 else None;adapter_hashes=True if len(by_rep)==2 else None
    if len(by_rep)==2:
        for name in by_rep[0]:
            x,y=by_rep[0][name],by_rep[1][name]
            trajectory &= x['selected_requests']==y['selected_requests'] and [r['verification_calls'] for r in x['rows']]==[r['verification_calls'] for r in y['rows']]
            if name!='frozen':adapter_hashes &= x['final_lora_sha256']==y['final_lora_sha256']
    gains=[]
    for ri,arms in enumerate(by_rep):
        h=arms['hard']['tokens_per_second'];gains.append(dict(replica=ri,hard_vs_frozen=h/arms['frozen']['tokens_per_second']-1,hard_vs_latest=h/arms['latest']['tokens_per_second']-1))
    promotion=len(gains)==2 and trajectory and all(g['hard_vs_frozen']>=.02 and g['hard_vs_latest']>=.02 for g in gains)
    assert promotion==data['promotion_passed']
    return dict(correctness_and_receipts_passed=True,requests=n,summary=summary,trajectory_reproduced=trajectory,
        final_adapter_hashes_reproduced=adapter_hashes,promotion_comparisons=gains,promotion_passed=promotion,
        caveats=['Two counterbalanced timing repetitions with same seed/data,not independent data replicates.',
            'Development pool; no sealed test or novelty claim.',
            'Capture already included in serving; host subscopes must not be added twice.',
            'Exact logical storage/transfer payloads are not a hardware bus profiler.'])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    data=json.loads(a.results.read_text());report=audit(data);report['results_sha256']=hashlib.sha256(a.results.read_bytes()).hexdigest()
    with a.output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:report[k] for k in ['trajectory_reproduced','final_adapter_hashes_reproduced','promotion_comparisons','promotion_passed']},indent=2))


if __name__=='__main__':main()

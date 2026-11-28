"""Audit and summarize the fixed three-arm live trace pilot; no inferential claim."""
import argparse
import hashlib
import json
import math
from pathlib import Path

PHASES=['input_preparation_seconds','serving_seconds','label_collection_seconds','batch_transfer_seconds','update_seconds','deployment_seconds','boundary_checkpoint_seconds']


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();d=json.loads(a.results.read_text());m=d['manifest']
    if not all(d[x] for x in ['passed','output_equivalence','labels_exact','trace_hidden_parity','target_immutable']):raise ValueError('failed correctness gate')
    arms={x['arm']:x for x in d['arms']}
    if set(arms)!={'frozen','head_extra_teacher','head_verified_trace'}:raise ValueError('missing controls')
    n=len(m['prompts']);report={}
    for name,arm in arms.items():
        if len(arm['rows'])!=n:raise ValueError('incomplete arm')
        for i,row in enumerate(arm['rows']):
            assert row['request']==i and row['prompt_id']==m['prompts'][i]['id']
            assert math.isclose(row['method_seconds'],sum(row[p] for p in PHASES),abs_tol=1e-8)
            if name!='frozen':assert row['label_alignment_exact'] and row['optimizer_updates']==i+1
            if name=='head_verified_trace':assert row['label_collection_seconds']==0 and row['all_required_positions_available']
        total=sum(r['method_seconds'] for r in arm['rows'])+arm['adaptive_setup_seconds']+arm['initial_deployment_seconds']
        assert math.isclose(total,arm['primary_method_seconds'],abs_tol=1e-8)
        report[name]=dict(useful_tokens=arm['useful_tokens'],primary_method_seconds=total,tokens_per_second=arm['primary_tokens_per_second'],
            adaptive_setup_seconds=arm['adaptive_setup_seconds'],initial_deployment_seconds=arm['initial_deployment_seconds'],
            phases={p:sum(r[p] for r in arm['rows']) for p in PHASES},
            capture_host_seconds=sum(r.get('capture_host_seconds',0) for r in arm['rows']),
            research_reference_seconds=sum(r['diagnostic_reference_seconds'] for r in arm['rows']),
            zero_extension_cycles=sum(r.get('zero_extension_cycles',0) for r in arm['rows']))
    for i in range(n):
        assert len({tuple(v['rows'][i]['token_ids']) for v in arms.values()})==1
    extra,trace=arms['head_extra_teacher'],arms['head_verified_trace']
    assert extra['learner_initial_sha256']==trace['learner_initial_sha256']
    assert extra['optimizer_fresh'] and trace['optimizer_fresh']
    fixed=arms['frozen']['primary_method_seconds'];et=extra['primary_method_seconds'];tt=trace['primary_method_seconds']
    summary=dict(correctness_passed=True,requests=n,arm_order=m['arms'],arms=report,
        trace_vs_extra_throughput_change=et/tt-1,trace_vs_frozen_throughput_change=fixed/tt-1,
        extra_vs_frozen_throughput_change=fixed/et-1,
        initial_learner_sha256=trace['learner_initial_sha256'],results_sha256=hashlib.sha256(a.results.read_bytes()).hexdigest(),
        caveats=['One predeclared whole-arm order; no replicated timing inference.',
            'Synthetic/reserved development prompts,not sealed confirmation.',
            'Capture is already included in serving; do not add its subscope twice.',
            'Research reference/parity excluded from method but recorded separately.',
            'No cross-GPU-run latency comparison or general method claim.'])
    with a.output.open('x') as f:json.dump(summary,f,indent=2)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['arms','caveats']},indent=2))


if __name__=='__main__':main()

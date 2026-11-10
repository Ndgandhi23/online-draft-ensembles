"""Locked five-arm descriptive analysis; no statistical efficacy claims."""
import argparse,json,math
from pathlib import Path


def ratio(rows):return sum(r['useful_tokens'] for r in rows)/sum(r['verification_calls'] for r in rows)


def analyze(data):
 if not data.get('passed') or len(data['arms'])!=5:raise ValueError('complete passed five-arm run required')
 arms=data['arms'];base=next(a for a in arms if a['name']=='frozen');table=[]
 for arm in arms:
  rows=arm['rows']
  if len(rows)!=64:raise ValueError('incomplete arm')
  for row,reference in zip(rows,base['rows']):
   if row['prompt_id']!=reference['prompt_id'] or row['token_ids']!=reference['token_ids']:raise ValueError('unpaired prompts/outputs')
   if len(row['accepted_draft_lengths'])!=row['verification_calls']:raise ValueError('invalid calls')
   if sum(x+1 for x in row['accepted_draft_lengths'])!=row['actual_generated_tokens']:raise ValueError('invalid actual output count')
   costs=sum(row[k] for k in ['input_preparation_seconds','serving_seconds','teacher_collection_seconds','update_seconds','deployment_seconds'])
   if abs(costs-row['method_seconds'])>1e-8:raise ValueError('phase sum mismatch')
  cost=arm['adaptive_setup_seconds']+arm['initial_deployment_seconds']+sum(r['method_seconds'] for r in rows)
  if abs(cost-arm['primary_method_seconds'])>1e-8:raise ValueError('arm sum mismatch')
  if arm['end_full_target_parameter_sha256']!=data['initial_full_target_parameter_sha256']:raise ValueError('teacher changed')
  table.append(dict(name=arm['name'],trainable_parameters=arm['trainable_parameters'],useful_tokens=arm['useful_tokens'],
    calls=arm['verification_calls'],tokens_per_call=ratio(rows),primary_seconds=cost,
    primary_tps=arm['primary_tokens_per_second'],serving_tps=arm['serving_tokens_per_second'],
    domain_proxy={d:ratio([r for r in rows if r['domain']==d]) for d in ['math','sql']},
    segment_proxy=[ratio([r for r in rows if r['segment']==s]) for s in [0,1,2]],
    phases={k:sum(r[k] for r in rows) for k in ['serving_seconds','teacher_collection_seconds','update_seconds','deployment_seconds']},
    clipping_fraction=sum(r.get('gradient_clipped',False) for r in rows)/64 if arm['kind']!='frozen' else None))
 loras=[r for r in table if r['name'].startswith('lora')];fulls=[r for r in table if r['name'].startswith('full')]
 # Common whole-stream selection; exact ties resolve toward lower LR, never domain-specific winners.
 best_lora=max(loras,key=lambda r:(r['tokens_per_call'],-float(r['name'].split('_')[1])))
 best_full=max(fulls,key=lambda r:(r['tokens_per_call'],-float(r['name'].split('_')[1])))
 frozen=next(r for r in table if r['name']=='frozen')
 relative={baseline['name']:best_full['tokens_per_call']/baseline['tokens_per_call'] for baseline in [best_lora,frozen]}
 domain_nonregression={d:all(best_full['domain_proxy'][d]>=b['domain_proxy'][d] for b in [best_lora,frozen]) for d in ['math','sql']}
 return dict(table=table,best_common_lora=best_lora['name'],best_common_full=best_full['name'],full_quality_ratios=relative,
   whole_stream_quality_gate=all(v>=1.03 for v in relative.values()),domain_nonregression=domain_nonregression,
   promotion_pass=all(v>=1.03 for v in relative.values()) and all(domain_nonregression.values()),
   caveats=['Single development stream, two LRs per adaptation family; no SOTA, confirmation or timing-inference claim.',
            'Quality proxy is useful tokens per actual verification call, not chain tau.',
            'Whole-arm order fixed after seeded randomization; repeated time comparisons need counterbalancing.',
            'Method TPS includes adaptive setup/teacher collection/training/deployment; common references/warmups/integrity diagnostics and final research checkpoint excluded.'])


def main():
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 if a.output.exists():raise ValueError('fresh analysis path required')
 data=json.loads(a.input.read_text());a.output.write_text(json.dumps(analyze(data),indent=2))


if __name__=='__main__':main()

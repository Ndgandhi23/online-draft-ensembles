"""Recompute phase accounting and the prospective component gate."""
import argparse,json,math
from pathlib import Path

def analyze(result):
 assert result['passed'] and result['teacher_immutable'] and result['mappings_immutable'] and result['output_equivalence']
 arms={(a['repetition'],a['name']):a for a in result['arms']}
 output={'development_only':True,'timing_replicas_not_independent_seeds':True,'replicas':[],'candidates':{}}
 for rep in [0,1]:
  records={}
  for name in ['frozen','full','lora','body','output','hybrid']:
   arm=arms[rep,name];assert len(arm['rows'])==64
   tokens=sum(r['useful_tokens'] for r in arm['rows']);calls=sum(r['verification_calls'] for r in arm['rows'])
   assert arm['end_full_target_parameter_sha256']==result['initial_full_target_parameter_sha256']
   if rep==1:assert arm['replica_trajectory_and_model_exact']
   for r in arm['rows']:
    if name!='frozen':assert math.isfinite(r['loss']) and math.isfinite(r['gradient_norm']) and r['label_alignment_exact']
    assert abs(r['method_seconds']-sum(r[k] for k in ['input_preparation_seconds','serving_seconds','teacher_collection_seconds','update_seconds','deployment_seconds']))<1e-9
    assert r['verification_calls']==len(r['accepted_draft_lengths'])
    assert sum(x+1 for x in r['accepted_draft_lengths'])==r['actual_generated_tokens']
   seconds=arm['adaptive_setup_seconds']+arm['initial_deployment_seconds']+sum(r['method_seconds'] for r in arm['rows'])
   assert abs(seconds-arm['primary_method_seconds'])<1e-9
   records[name]=dict(tokens_per_call=tokens/calls,tokens_per_second=tokens/seconds,method_seconds=seconds,
    setup_seconds=arm['adaptive_setup_seconds'],phases={k:sum(r[k] for r in arm['rows']) for k in ['serving_seconds','teacher_collection_seconds','update_seconds','deployment_seconds']},
    domain_tokens_per_call={d:sum(r['useful_tokens'] for r in arm['rows'] if r['domain']==d)/sum(r['verification_calls'] for r in arm['rows'] if r['domain']==d) for d in ['math','sql']})
  output['replicas'].append(records)
 for name in ['body','output','hybrid']:
  rows=[]
  for records in output['replicas']:
   candidate,full,lora,frozen=(records[x] for x in [name,'full','lora','frozen'])
   quality=candidate['tokens_per_call']/full['tokens_per_call'];domains={d:candidate['domain_tokens_per_call'][d]/full['domain_tokens_per_call'][d] for d in ['math','sql']}
   timing={baseline:candidate['tokens_per_second']/records[baseline]['tokens_per_second'] for baseline in ['full','lora','frozen']}
   rows.append(dict(quality_ratio_to_full=quality,domain_quality_ratios=domains,tps_ratios=timing,passed=quality>=.99 and min(domains.values())>=.98 and timing['full']>=1.02 and timing['lora']>=1.02))
  output['candidates'][name]=dict(replicas=rows,promoted=all(x['passed'] for x in rows))
 return output
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('results',type=Path);a=p.parse_args();out=analyze(json.loads(a.results.read_text()));a.results.with_name('analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['candidates'],indent=2))

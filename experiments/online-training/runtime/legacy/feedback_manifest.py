"""Lock real prompt-only development inputs, excluding fresh confirmation data."""
import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parent


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--fresh-plan',type=Path,default=ROOT/'results/output_study/fresh_confirmation_v1/locked_plan.json')
    ap.add_argument('--live-reserved',type=Path,default=ROOT/'live_online_reserved_prompts.json');a=ap.parse_args()
    if a.output.exists():raise ValueError('fresh output required')
    import torch
    plan=json.loads(a.fresh_plan.read_text());reserved=json.loads(a.live_reserved.read_text())
    excluded=set();forbidden=set(plan.get('dev_prompt_hashes',[]))
    for seed,data in plan['by_seed'].items():
        excluded.update(map(tuple,data['unique_training_ids']));forbidden.update(data['prompt_sha256'].values())
    excluded.update(tuple(v) for values in plan.get('dev',{}).values() for v in values)
    prior=set(map(tuple,plan['prior_excluded_ids']));prior.update((r['split'],r['index']) for r in reserved['prompts'])
    cache=ROOT.parent/'MoEficationSetUp/cache/views';splits=['gsm_train11','spider_train11','math_dev11','sql_dev11']
    meta={s:torch.load(cache/(s+'_meta.pt'),map_location='cpu',weights_only=True) for s in splits}
    used=set(forbidden);pools={};audit={}
    for domain,train,dev in [('math','gsm_train11','math_dev11'),('sql','spider_train11','sql_dev11')]:
        items=sorted([v for v in prior if v[0]==train]+[(dev,i) for i in range(len(meta[dev]['P']))])
        random.Random(20261110).shuffle(items);pool=[]
        for split,index in items:
            if (split,index) in excluded:continue
            m=meta[split];P=int(m['P'][index])
            if not 2<=P<=256:continue
            off=int(m['off'][index]);tokens=m['tok'][off:off+P].long()
            h=hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
            if h in used:continue
            used.add(h);pool.append(dict(id=f'{split}:{index}',split=split,index=index,domain=domain,prompt_tokens=tokens.tolist(),prompt_sha256=h))
        if len(pool)<66:raise ValueError(f'need66 unique {domain} prompts, found{len(pool)}')
        pools[domain]=pool;audit[domain]=dict(eligible_unique=len(pool),needed=66)
    math=pools['math'][:64];sql=pools['sql'][:64]
    prompts=math[:32]+sql+math[32:];warm=pools['math'][64:66]+pools['sql'][64:66]
    assert len({r['prompt_sha256'] for r in prompts+warm})==132
    assert not {(r['split'],r['index']) for r in prompts+warm}&excluded
    assert not {r['prompt_sha256'] for r in prompts+warm}&forbidden
    out=dict(kind='LOCKED real development prompts; no completion filtering',selection_seed=20261110,prompt_cap=256,
        schedule='math32-SQL64-math32',prompts=prompts,warmup_prompts=warm,eligible=audit,
        excluded_fresh_ids=sorted(excluded),excluded_fresh_hashes=sorted(forbidden),excluded_count=len(excluded),
        source_sha256=digest(__file__),fresh_plan=str(a.fresh_plan),fresh_plan_sha256=digest(a.fresh_plan),
        reserved_file_sha256=digest(a.live_reserved),metadata_sha256={s:digest(cache/(s+'_meta.pt')) for s in splits},
        prompt_hash_definition='SHA256 of complete meta.P prompt tokens as native int64 bytes',
        selection='Only consumed train IDs from preconfirmation prior_excluded_ids/live32 reservations or math/sql development pool; promptP<=256; no exact,len,lo,hi,response,label,acceptance or outcome access.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps(dict(output=str(a.output),unique_prompts=128,warmups=4,eligible=audit,fresh_overlap=0)))


if __name__=='__main__':main()

"""Freeze fresh disjoint output-calibration development plans before execution."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
from optimizer_study import digest_file

TRAIN=('gsm_train11','spider_train11','code_train11')
DEV=('math_dev11','sql_dev11','code_dev11')


def collect_ids(value, allowed):
    found=set()
    if isinstance(value,list):
        if len(value)==2 and isinstance(value[0],str) and value[0] in allowed and isinstance(value[1],int):
            found.add(tuple(value))
        else:
            for item in value:found.update(collect_ids(item,allowed))
    elif isinstance(value,dict):
        for item in value.values():found.update(collect_ids(item,allowed))
    return found


def assign_disjoint(pools,seeds=(17,41,83),counts=None):
    counts=counts or dict(math=80,sql=40,code=40)
    remaining={name:list(items) for name,items in pools.items()}
    for name,items in remaining.items():
        if len(items)<counts[name]*len(seeds):raise ValueError(f'insufficient fresh {name}: {len(items)}')
        random.Random(20261110).shuffle(items)
    result={}
    for index,seed in enumerate(seeds):
        result[str(seed)]={name:items[index*counts[name]:(index+1)*counts[name]] for name,items in remaining.items()}
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--reserved',type=Path,default=Path('experiments/online-training/live_online_reserved_prompts.json'))
    a=ap.parse_args()
    if a.output.exists():raise ValueError('fresh locked plan path required')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'MoEficationSetUp/code'))
    import e3_views as e3
    prior=set();source_files={}
    for path in sorted(Path('experiments/online-training').rglob('*.json')):
        if path==a.reserved:continue
        try:data=json.loads(path.read_text())
        except (ValueError,OSError):continue
        ids=collect_ids(data,set(TRAIN+DEV))
        if ids:
            prior.update(ids);source_files[str(path)]=digest_file(path)
    def tokens(item):
        m=e3.split(item[0]).meta;i=item[1];off=int(m['off'][i]);P=int(m['P'][i])
        return m['tok'][off:off+P].long()
    def prompt_hash(item):return hashlib.sha256(tokens(item).numpy().tobytes()).hexdigest()
    reserved_data=json.loads(a.reserved.read_text());reserved=set();reserved_hashes=set()
    for record in reserved_data['prompts']:
        item=(record['split'],record['index']);reserved.add(item)
        if tokens(item).tolist()!=record['prompt_tokens']:raise AssertionError('reserved/cached full prompt mismatch')
        reserved_hashes.add(prompt_hash(item))
    previous_hashes={prompt_hash(item) for item in prior}
    def candidates(split):
        m=e3.split(split).meta
        return [(split,i) for i in range(len(m['len'])) if bool(m['exact'][i]) and 8<int(m['len'][i])<=512 and int(m['lo'][i])<int(m['len'][i])-7 and int(m['hi'][i])>int(m['lo'][i])]
    newdev={}
    for name,split in zip(('math','sql','code'),DEV):
        newdev[name]=[]
        for item in candidates(split):
            h=prompt_hash(item)
            if item not in prior and h not in previous_hashes|reserved_hashes:
                newdev[name].append(item)
                if len(newdev[name])==2:break
        if len(newdev[name])!=2:raise ValueError('insufficient fresh development panel')
    devhashes={prompt_hash(item) for items in newdev.values() for item in items}
    forbidden_hashes=previous_hashes|reserved_hashes|devhashes
    pools={};availability={};dedup=set()
    for name,split in zip(('math','sql','code'),TRAIN):
        candidates_=candidates(split);fresh=[]
        for item in candidates_:
            h=prompt_hash(item)
            if item not in prior|reserved and h not in forbidden_hashes|dedup:
                fresh.append(item);dedup.add(h)
        pools[name]=fresh
        availability[name]=dict(total_eligible=len(candidates_),fresh_unique=len(fresh),needed=240 if name=='math' else 120)
    assignments=assign_disjoint(pools)
    permutations=list(itertools.permutations(('output4','head1','head2')))
    random.Random(20261110).shuffle(permutations)
    by_seed={};all_chosen=set();all_hashes=set();index=0
    for seed,parts in assignments.items():
        math=parts['math'];streams={};orders={}
        for stream,other in [('mathsql','sql'),('mathcode','code')]:
            streams[stream]=math[:40]+parts[other]+math[40:]
            orders[stream]=permutations[index];index+=1
        chosen=set(item for stream in streams.values() for item in stream)
        hashes={prompt_hash(item) for item in chosen}
        assert not chosen&(prior|reserved|all_chosen)
        assert not hashes&(forbidden_hashes|all_hashes)
        all_chosen.update(chosen);all_hashes.update(hashes)
        by_seed[seed]=dict(streams=streams,dev=newdev,arm_order=orders,unique_training_ids=sorted(chosen),prompt_sha256={f'{n}:{i}':prompt_hash((n,i)) for n,i in chosen})
    plan=dict(status='LOCKED_FRESH_DEVELOPMENT',seeds=[17,41,83],requests=120,max_length=512,starts=32,by_seed=by_seed,availability=availability,
              prior_excluded_ids=sorted(prior),prior_prompt_hash_count=len(previous_hashes),reserved_ids=sorted(reserved),reserved_prompt_hashes=sorted(reserved_hashes),reserved_file=str(a.reserved),reserved_file_sha256=digest_file(a.reserved),
              dev=newdev,dev_prompt_hashes=sorted(devhashes),prior_source_sha256=source_files,
              prepare_source_sha256=digest_file(__file__),command=[sys.executable]+sys.argv,
              prompt_hash_definition='SHA256 of complete meta.P prompt tokens as native int64 bytes; reserved live prompt token lists verified exactly. Prior lo+1 hash was conservative shorter prefix; all historical hashes recomputed here.',
              assertions='All chosen prompts disjoint across seeds, prioronlineIDs/fullprompt hashes, allprior/newdevhashes andlive32reservations. Math prompts intentionally shared between same-seed two streams. All6armorderpermutations exactly once.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as out:json.dump(plan,out,indent=2)
    print(json.dumps(dict(availability=availability,dev=newdev,chosen_unique=len(all_chosen),reserved_overlap=0,prior_overlap=0,by_seed={seed:data['arm_order'] for seed,data in by_seed.items()})))


if __name__=='__main__':main()

"""Locked synthetic-prompt checkpoint transfer, not net online adaptation evidence."""
import argparse,hashlib,json,os,random,sys,time
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
ROOT=Path(__file__).resolve().parent


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(path):
    if path.exists():raise ValueError('fresh manifest required')
    system='A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user\'s questions. '
    questions=[('math_rates','A train travels 180 kilometers in 3 hours. At the same speed, how far does it travel in 5 hours? Explain.'),
      ('math_fraction','A recipe uses 3 cups of flour for 12 muffins. How much flour is needed for 30 muffins? Explain.'),
      ('math_algebra','Solve 3x + 7 = 31 and check the result.'),
      ('math_sum','What is the sum of the first 20 positive integers? Show a concise derivation.'),
      ('code_palindrome','Write a Python function that checks whether a string is a palindrome, ignoring spaces and capitalization.'),
      ('code_unique','Write a Python function that removes duplicate elements from a list while preserving their first occurrence.'),
      ('code_binary','Write an iterative binary search function in Python returning the index or -1.'),
      ('code_words','Write a Python function that counts word frequencies in a string, ignoring capitalization.')]
    prompts=[dict(id=n,prompt=system+'USER: '+q+' ASSISTANT:') for n,q in questions]
    checkpoints=dict(frozen=None,all8=str(ROOT/'locality_study/extension_s31/math_code_return_all8_lr0.0001_state.pt'),
                     ffn=str(ROOT/'locality_study/extension_s31/math_code_return_ffn_lr0.0001_state.pt'))
    rng=random.Random(20261110);orders=[]
    # Six repeats give exact position balance: each checkpoint occupies each slot twice.
    for prompt in prompts:
        base=list(checkpoints);rng.shuffle(base)
        schedule=[base[k:]+base[:k] for k in range(3)]
        schedule += [list(reversed(order)) for order in schedule]
        rng.shuffle(schedule);orders.append(schedule)
    sources=[Path(__file__),ROOT/'adapter_export.py',ROOT/'live_eval.py']
    data=dict(kind='offline checkpoint transfer diagnostic',tokens=64,repeats=6,prompts=prompts,orders=orders,
      checkpoints=checkpoints,checkpoint_sha256={k:digest(v) for k,v in checkpoints.items() if v},
      source_sha256={p.name:digest(p) for p in sources},upstream_commit='4a9cf3a1f6cd4a294e6d30a4e7c77cba246d7ca5',
      dtype='float32 target and draft',gpu_map='visible0:embedding,layers0-15,lm_head;visible1:layers16-31,norm,ea_layer',
      rng_seed=20261110,training_cost_scope='Excluded: previously trained NF4-cache checkpoints; no online net-benefit claim',
      caveats=['Synthetic development prompts fixed before measurement; no sealed pool.',
               'Two schedules are not combined here; final blocked-stream seed31 checkpoints chosen prospectively.',
               'Different target numerics than NF4 training cache; offline transfer only.',
               'Swap/load/warmup time logged separately; all device synchronization inside generation timing.'])
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2))


def run(manifest,output,upstream):
    import torch
    from adapter_export import export_state
    from live_eval import target_greedy,useful_tokens,synchronize_devices
    if output.exists():raise ValueError('fresh output required')
    m=json.loads(manifest.read_text())
    for name,h in m['source_sha256'].items():
        if digest(ROOT/name)!=h:raise ValueError('source changed after freeze: '+name)
    for name,h in m['checkpoint_sha256'].items():
        if digest(m['checkpoints'][name])!=h:raise ValueError('checkpoint changed')
    sys.path.insert(0,str(upstream));from eagle.model.ea_model import EaModel
    cache=ROOT.parent/'MoEficationSetUp/cache'
    start=time.perf_counter()
    mapping={'model.embed_tokens':0,'model.norm':1,'lm_head':0}
    mapping.update({'model.layers.'+str(i):0 if i<16 else 1 for i in range(32)})
    torch.backends.cuda.matmul.allow_tf32=False
    model=EaModel.from_pretrained(base_model_path=str(cache/'vicuna'),ea_model_path=str(cache/'eagle_head'),
        torch_dtype=torch.float32,local_files_only=True,device_map=mapping).eval()
    public=torch.load(cache/'eagle_head/pytorch_model.bin',map_location='cpu',weights_only=True)
    ck=torch.load(cache/'ckpt/e9_T1_12k.pt',map_location='cpu',weights_only=True)
    states={name:export_state(public,ck,torch.load(p,map_location='cpu',weights_only=True)['lora'] if p else None)
            for name,p in m['checkpoints'].items()}
    synchronize_devices();load_seconds=time.perf_counter()-start
    result=dict(manifest_sha256=digest(manifest),manifest=m,load_seconds=load_seconds,rows=[],output_equivalence=True,
                valid_for_speed_comparison=False,caveat='Offline transfer only; no integrated training cost or online speed claim.')
    def save():output.write_text(json.dumps(result,indent=2))
    def swap(name):
        synchronize_devices();t=time.perf_counter();model.ea_layer.load_state_dict(states[name],strict=True)
        model.ea_layer.reset_kv();synchronize_devices();return time.perf_counter()-t
    with torch.inference_mode():
      for pi,prompt in enumerate(m['prompts']):
        ids=model.tokenizer(prompt['prompt'],return_tensors='pt').input_ids.to('cuda:0')
        warm=[]
        for name in states:
            seconds=swap(name);t=time.perf_counter();model.eagenerate(ids,max_new_tokens=m['tokens']-1);synchronize_devices()
            warm.append(dict(checkpoint=name,swap_seconds=seconds,generation_seconds=time.perf_counter()-t))
        target_greedy(model,ids,m['tokens']);synchronize_devices()
        rows=[]
        reference=None
        for repeat,order in enumerate(m['orders'][pi]):
            synchronize_devices();t=time.perf_counter();target=target_greedy(model,ids,m['tokens']);synchronize_devices()
            target_seconds=time.perf_counter()-t
            truth=useful_tokens(target,ids.shape[1],m['tokens'],model.tokenizer.eos_token_id)
            if reference is None:reference=truth
            target_equal=truth==reference
            for position,name in enumerate(order):
                swap_seconds=swap(name)
                synchronize_devices();t=time.perf_counter();got=model.eagenerate(ids,max_new_tokens=m['tokens']-1);synchronize_devices()
                seconds=time.perf_counter()-t
                tokens=useful_tokens(got,ids.shape[1],m['tokens'],model.tokenizer.eos_token_id)
                equal=tokens==truth and target_equal
                rows.append(dict(repeat=repeat,position=position,checkpoint=name,seconds=seconds,swap_seconds=swap_seconds,
                    useful_tokens=len(tokens),actual_tokens=got.shape[1]-ids.shape[1],token_ids=tokens,equals_target=equal))
                if not equal:result['output_equivalence']=False
            rows.append(dict(repeat=repeat,checkpoint='target',seconds=target_seconds,useful_tokens=len(truth),token_ids=truth,stable_target=target_equal))
        result['rows'].append(dict(prompt=prompt,input_tokens=ids.shape[1],warmup=warm,runs=rows))
        save();print('PROMPT_DONE',prompt['id'],'equivalence',result['output_equivalence'],flush=True)
        if not result['output_equivalence']:raise AssertionError('persisted output mismatch; no speed comparison')
    result['valid_for_speed_comparison']=result['output_equivalence']
    result['totals']={name:dict(seconds=sum(r['seconds'] for row in result['rows'] for r in row['runs'] if r['checkpoint']==name),
       useful_tokens=sum(r['useful_tokens'] for row in result['rows'] for r in row['runs'] if r['checkpoint']==name)) for name in [*states,'target']}
    save()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--prepare',action='store_true');ap.add_argument('--output',type=Path);ap.add_argument('--upstream',type=Path);a=ap.parse_args()
    if a.prepare:prepare(a.manifest)
    else:
        if a.output is None or a.upstream is None:raise ValueError('output/upstream required')
        run(a.manifest,a.output,a.upstream)


if __name__=='__main__':main()

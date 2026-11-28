"""Paired live frozen/adapted EAGLE1 evaluator; synthetic development prompts only.

Uses official speculative decoder. Target-only path avoids its unused final
forward. Runtime includes speculative overshoot; useful output count is capped.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import torch
from adapter_export import export_state


@torch.inference_mode()
def target_greedy(model, ids, limit):
    from eagle.model.kv_cache import initialize_past_key_values
    from eagle.model.utils import reset_tree_mode
    model.ea_layer.reset_kv()
    reset_tree_mode(model)
    if not hasattr(model,'past_key_values'):
        model.past_key_values,model.past_key_values_data,model.current_length_data=initialize_past_key_values(model.base_model)
    model.current_length_data.zero_()
    past=model.past_key_values
    out=model.base_model(ids,past_key_values=past,use_cache=True)
    result=ids.clone()
    for step in range(limit):
        token=out.logits[:,-1:].argmax(-1)
        result=torch.cat([result,token],dim=-1)
        if int(token.item())==model.tokenizer.eos_token_id or step+1==limit:
            break
        out=model.base_model(token,past_key_values=past,use_cache=True)
    return result


def useful_tokens(output,input_length,limit,eos):
    ids=output[0,input_length:].tolist()[:limit]
    return ids[:ids.index(eos)+1] if eos in ids else ids


def synchronize_devices():
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--upstream',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--repeats',type=int,default=5)
    ap.add_argument('--float32-model-parallel',action='store_true')
    ap.add_argument('--tokens',type=int,default=64)
    ap.add_argument('--draft',choices=['public','T1k12'],default='T1k12')
    ap.add_argument('--lora-state',type=Path)
    ap.add_argument('--training-seconds',type=float,default=0)
    a=ap.parse_args()
    if a.output.exists() or a.repeats<(3 if a.float32_model_parallel else 5) or not 1<=a.tokens<=128 or a.training_seconds<0:
        raise ValueError('fresh bounded run with >=5 repeats required')
    sys.path.insert(0,str(a.upstream))
    from eagle.model.ea_model import EaModel
    root=Path(__file__).resolve().parents[1]/'MoEficationSetUp/cache'
    torch.backends.cuda.matmul.allow_tf32=False
    load_start=time.perf_counter()
    load_kwargs=dict(torch_dtype=torch.float16,local_files_only=True)
    if a.float32_model_parallel:
        # Explicit map keeps logits/input IDs together; official naive concatenates them.
        mapping={'model.embed_tokens':0,'model.norm':1,'lm_head':0}
        mapping.update({'model.layers.'+str(i):0 if i<16 else 1 for i in range(32)})
        load_kwargs=dict(torch_dtype=torch.float32,local_files_only=True,device_map=mapping)
    model=EaModel.from_pretrained(base_model_path=str(root/'vicuna'),ea_model_path=str(root/'eagle_head'),**load_kwargs).eval()
    if not a.float32_model_parallel:model.cuda()
    if a.draft=='T1k12':
        public=torch.load(root/'eagle_head/pytorch_model.bin',map_location='cpu',weights_only=True)
        checkpoint=torch.load(root/'ckpt/e9_T1_12k.pt',map_location='cpu',weights_only=True)
        lora=torch.load(a.lora_state,map_location='cpu',weights_only=True)['lora'] if a.lora_state else None
        model.ea_layer.load_state_dict(export_state(public,checkpoint,lora),strict=True)
    elif a.lora_state:
        raise ValueError('LoRA study states require T1k12')
    synchronize_devices();load_seconds=time.perf_counter()-load_start
    prompts=['USER: Compute 17 + 28. Explain briefly. ASSISTANT:',
             'USER: Write a Python function that returns the square of an integer. ASSISTANT:']
    rows=[]
    with torch.inference_mode():
        for prompt in prompts:
            ids=model.tokenizer(prompt,return_tensors='pt').input_ids.cuda()
            run=lambda mode:target_greedy(model,ids,a.tokens) if mode=='target' else model.eagenerate(ids,max_new_tokens=a.tokens-1)
            # Excluded warmups allocate the same reusable caches and exercise both paths.
            for mode in ['target','speculative']:run(mode)
            reference=None
            records=[]
            for repeat in range(a.repeats):
                for mode in (['target','speculative'] if repeat%2==0 else ['speculative','target']):
                    synchronize_devices();start=time.perf_counter()
                    output=run(mode)
                    synchronize_devices();seconds=time.perf_counter()-start
                    tokens=useful_tokens(output,ids.shape[1],a.tokens,model.tokenizer.eos_token_id)
                    if reference is None:reference=tokens
                    equal=tokens==reference
                    records.append(dict(repeat=repeat,mode=mode,seconds=seconds,useful_tokens=len(tokens),
                                        actual_tokens=output.shape[1]-ids.shape[1],token_ids=tokens,equals_reference=equal))
            rows.append(dict(prompt=prompt,input_tokens=ids.shape[1],token_ids=reference,records=records))
    totals={mode:dict(seconds=sum(r['seconds'] for row in rows for r in row['records'] if r['mode']==mode),
                      useful_tokens=sum(r['useful_tokens'] for row in rows for r in row['records'] if r['mode']==mode))
            for mode in ['target','speculative']}
    for mode,value in totals.items():value['tokens_per_second']=value['useful_tokens']/value['seconds']
    # Training cost is a caller-provided measured total, charged once to this workload.
    totals['speculative']['training_inclusive_tokens_per_second']=totals['speculative']['useful_tokens']/(totals['speculative']['seconds']+a.training_seconds)
    result=dict(config=vars(a)|{'upstream':str(a.upstream),'output':str(a.output),'lora_state':str(a.lora_state)},
        device=torch.cuda.get_device_name(),torch_version=torch.__version__,load_seconds=load_seconds,
        upstream_commit='4a9cf3a1f6cd4a294e6d30a4e7c77cba246d7ca5',
        source_sha256=digest(__file__),rows=rows,totals=totals,output_equivalence=all(r['equals_reference'] for row in rows for r in row['records']),
        caveats=['Synthetic development prompts; repeated timing, no confidence interval or sealed test.',
                 'Live target fp32-model-parallel or fp16 as configured differs NF4 training-cache domain; no quantization parity.',
                 'Warmup/loading/tokenization excluded; speculative overshoot fully timed but not counted useful.',
                 'Training cost caller-supplied; zero means frozen inference only, not online adaptation evidence.'])
    result['valid_for_speed_comparison']=result['output_equivalence']
    if not result['output_equivalence']:
        for value in result['totals'].values():
            value.pop('tokens_per_second',None)
            value.pop('training_inclusive_tokens_per_second',None)
    a.output.write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()

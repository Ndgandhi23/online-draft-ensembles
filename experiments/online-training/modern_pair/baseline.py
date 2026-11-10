"""Official EAGLE3 two-prompt frozen correctness feasibility, no adaptation."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,json,time,traceback
from pathlib import Path
import torch
from import_official import load_eagle3


def useful(output,P,N,eos):
 ids=output[0,P:].tolist()[:N]
 return ids[:ids.index(eos)+1] if eos in ids else ids


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 if a.output.exists():raise ValueError('fresh output required')
 m=json.loads(a.manifest.read_text());root=Path(__file__).resolve().parent
 for name,expected in m['runner_sha256'].items():
  if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:raise ValueError('runner changed')
 result=dict(manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),passed=False,rows=[],caveat='Frozen feasibility only; target naive computes extra final forward; no speed ratio.')
 def save():a.output.write_text(json.dumps(result,indent=2))
 try:
  torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
  cls=load_eagle3(m['source_path']);models={x['role']:x for x in m['models']}
  start=time.perf_counter()
  model=cls.from_pretrained(base_model_path=models['target']['local_dir'],eagle_model_path=models['draft']['local_dir'],
       torch_dtype=torch.float32,device_map={'':0},local_files_only=True,**m['tree']).eval()
  torch.cuda.synchronize();result['load_seconds']=time.perf_counter()-start
  layer=model.eagle_layer
  saved=torch.load(Path(models['draft']['local_dir'])/'pytorch_model.bin',map_location='cpu',weights_only=True)
  deployed=layer.state_dict();missing=set(deployed)-set(saved);unexpected=set(saved)-set(deployed)
  if unexpected or missing-{'embed_tokens.weight'}:raise AssertionError('unexpected draft checkpoint keys '+str((missing,unexpected)))
  if any(saved[k].shape!=deployed[k].shape for k in saved):raise AssertionError('draft checkpoint shape mismatch')
  for k in saved:
   if not torch.equal(saved[k].to(deployed[k].dtype),deployed[k].cpu()):raise AssertionError('draft weights not loaded exactly: '+k)
  result['checkpoint_compatibility']=dict(passed=True,missing_keys=sorted(missing),unexpected_keys=sorted(unexpected),
      missing_embedding_source='official loader copies target embedding',loaded_keys=len(saved))
  del saved
  actual=torch.arange(layer.config.draft_vocab_size,device=layer.d2t.device)+layer.d2t
  if actual.min()<0 or actual.max()>=layer.config.vocab_size or actual.unique().numel()!=layer.config.draft_vocab_size:
   raise AssertionError('invalid reduced draft vocabulary mapping')
  mask=torch.zeros(layer.config.vocab_size,dtype=torch.bool,device=actual.device);mask[actual]=True
  if not torch.equal(mask,layer.t2d.bool()):raise AssertionError('d2t/t2d membership mismatch')
  result['vocabulary_mapping']=dict(passed=True,draft_vocab=actual.numel(),target_vocab=layer.config.vocab_size,
      min_target_id=int(actual.min()),max_target_id=int(actual.max()),offset_encoding=True)
  result['gpu']=torch.cuda.get_device_name();result['target_dtype']=str(next(model.base_model.parameters()).dtype)
  result['peak_gpu_allocated_bytes']=torch.cuda.max_memory_allocated()
  for prompt in m['prompts']:
   c=m['chat_template'];text=model.tokenizer.apply_chat_template(prompt['messages'],tokenize=False,
        add_generation_prompt=c['add_generation_prompt'],enable_thinking=c['enable_thinking'])
   ids=model.tokenizer(text,return_tensors='pt',add_special_tokens=False).input_ids.cuda()
   runs=[]
   for mode in ['target','speculative']:
    torch.cuda.synchronize();start=time.perf_counter()
    output=(model.naive_generate(ids,max_new_tokens=m['tokens']-1,max_length=m['max_length']) if mode=='target' else
            model.eagle_generate(ids,max_new_tokens=m['tokens']-1,max_length=m['max_length']))
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    runs.append(dict(mode=mode,seconds=seconds,actual_tokens=output.shape[1]-ids.shape[1],
                     token_ids=useful(output,ids.shape[1],m['tokens'],model.tokenizer.eos_token_id)))
   same=runs[0]['token_ids']==runs[1]['token_ids']
   result['rows'].append(dict(prompt_id=prompt['id'],input_token_ids=ids[0].tolist(),rendered_chat=text,runs=runs,exact_equivalence=same));save()
   if not same:raise AssertionError('modern greedy prefix mismatch')
  result['passed']=True;save();print('PASS',flush=True)
 except Exception as e:
  result['failure']=dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc());save();raise


if __name__=='__main__':main()

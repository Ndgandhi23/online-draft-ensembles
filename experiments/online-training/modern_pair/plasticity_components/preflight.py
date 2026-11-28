"""New-subset correctness and exact baseline-control replay before screening."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from import_official import load_eagle3
from baseline import useful
from helpers import encode,generate,learner_update,parameter_fingerprint,create_learner,restore_and_deploy,check_export,sync


def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise ValueError('fresh output required')
 m=json.loads(a.manifest.read_text());plan=json.loads(Path(m['prompt_plan']).read_text());old=json.loads(Path(m['baseline_results']).read_text())
 models={x['role']:x['local_dir'] for x in m['models']};result=dict(passed=False,new_subsets={},baseline_reproduction={})
 def save():a.output.write_text(json.dumps(result,indent=2))
 try:
  torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
  server=load_eagle3(m['source_path']).from_pretrained(base_model_path=models['target'],eagle_model_path=models['draft'],
       torch_dtype=torch.float32,device_map={'':0},local_files_only=True,**m['tree']).eval()
  for p in server.base_model.parameters():p.requires_grad_(False)
  frozen={k:v.detach().cpu().clone() for k,v in server.eagle_layer.state_dict().items()};teacher_sha=parameter_fingerprint(server.base_model)
  mappings=(server.eagle_layer.d2t.clone(),server.eagle_layer.t2d.clone())
  for mode in ['body','output','hybrid','full','lora']:
   server.eagle_layer.load_state_dict(frozen,strict=True);server.eagle_layer.reset_kv()
   learner,layers,params,groups,opt,_=create_learner(server,frozen,models['draft'],m['source_path'],mode)
   initial={k:v.detach().cpu().clone() for k,v in learner.state_dict().items()}
   if mode in ['full','lora']:
    for prompt in m['warmups']:
     ids=encode(server,prompt);output,_,_=generate(server,ids);generated=useful(output,ids.shape[1],64,server.tokenizer.eos_token_id)
     learner_update(server,learner,layers,params,opt,ids,generated)
    opt,_,_=restore_and_deploy(server,learner,layers,groups,mode,initial)
    expected=next(x for x in old['arms'] if x['name']==('full_1e-5' if mode=='full' else 'lora_3e-4'))['rows'][:3]
    rows=[]
    for prompt,reference in zip(plan['prompts'][:3],expected):
     ids=encode(server,prompt);output,calls,accepted=generate(server,ids);tokens=useful(output,ids.shape[1],64,server.tokenizer.eos_token_id)
     row=learner_update(server,learner,layers,params,opt,ids,tokens)
     if calls!=reference['verification_calls'] or accepted!=reference['accepted_draft_lengths'] or tokens!=reference['token_ids']:raise AssertionError('control generation differs')
     for key in ['loss','gradient_norm','active_in_vocab_counts','known_response_counts','loss_by_depth']:
      if row[key]!=reference[key]:raise AssertionError('control trace differs: '+key)
     rows.append(dict(loss=row['loss'],gradient_norm=row['gradient_norm'],verification_calls=calls))
    result['baseline_reproduction'][mode]=dict(exact=True,rows=rows)
   else:
    rows=[]
    for index,prompt in enumerate(m['probes']):
     ids=encode(server,prompt);output,calls,accepted=generate(server,ids);tokens=useful(output,ids.shape[1],64,server.tokenizer.eos_token_id)
     reference=server.naive_generate(ids,max_new_tokens=63,max_length=512)
     if tokens!=useful(reference,ids.shape[1],64,server.tokenizer.eos_token_id):raise AssertionError('probe greedy output mismatch')
     completed=torch.cat([ids,torch.tensor([tokens],device='cuda')],1);before=check_export(server,learner,completed)
     row=learner_update(server,learner,layers,params,opt,ids,tokens);after=check_export(server,learner,completed)
     if not torch.equal(server.eagle_layer.d2t,mappings[0]) or not torch.equal(server.eagle_layer.t2d,mappings[1]):raise AssertionError('map changed')
     rows.append(dict(request=index,finite=True,before_export_max_abs=before,after_export_max_abs=after,
                      loss=row['loss'],gradient_norm=row['gradient_norm'],label_alignment_exact=row['label_alignment_exact']))
    result['new_subsets'][mode]=dict(passed=True,trainable_parameters=sum(p.numel() for p in params),rows=rows)
   save();print('PREFLIGHT_DONE',mode,flush=True)
   del learner,layers,params,groups,opt,initial;gc.collect();torch.cuda.empty_cache()
  if parameter_fingerprint(server.base_model)!=teacher_sha:raise AssertionError('teacher parameter changed')
  result['target_full_parameter_sha256']=teacher_sha;result['passed']=True;save()
 except Exception as error:
  import traceback
  result['failure']=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc());save();raise


if __name__=='__main__':main()

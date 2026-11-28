"""Six-arm component screen, two reversed-order timing replicas."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from transformers import LlamaConfig
from import_official import load_eagle3
from training_interface import load_training_class,add_adapters,merged_state,align_rope_to_deployed_config,token_ttt
from baseline import useful
from configure import configure,optimizer_for


def sync():torch.cuda.synchronize()


def parameter_fingerprint(model):
 digest=hashlib.sha256()
 with torch.no_grad():
  for name,parameter in sorted(model.named_parameters()):
   digest.update(name.encode());digest.update(str(parameter.shape).encode());digest.update(str(parameter.dtype).encode())
   digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
 return digest.hexdigest()


def encode(server,prompt):
 text=server.tokenizer.apply_chat_template([dict(role='user',content=prompt['user_content'])],tokenize=False,
                                          add_generation_prompt=True,enable_thinking=False)
 ids=server.tokenizer(text,return_tensors='pt',add_special_tokens=False).input_ids.cuda()
 if 'input_token_ids' in prompt and ids[0].tolist()!=prompt['input_token_ids']:raise AssertionError('locked model-token drift')
 if ids.shape[1]>256:raise AssertionError('prompt cap violated; no truncation')
 return ids


def generate(server,ids):
 output,new_tokens,last_step,accepted=server.eagle_generate(ids,max_new_tokens=63,max_length=512,log=True)
 calls=last_step+1
 if len(accepted)!=calls or sum(int(x)+1 for x in accepted)!=output.shape[1]-ids.shape[1] or new_tokens!=output.shape[1]-ids.shape[1]:
  raise AssertionError('verification-call/actual-output accounting mismatch')
 return output,calls,[int(x) for x in accepted]


def learner_update(server,learner,layers,params,optimizer,ids,generated):
 """No reference-cache argument or access: only the completed served request."""
 sync();start=time.perf_counter();completed=torch.cat([ids,torch.tensor([generated],device='cuda')],1)
 server.base_model.model.tree_mask=None
 with torch.no_grad():target=server.base_model(completed,output_hidden_states=True,use_cache=False)
 aux=torch.cat(target.hidden_states[:3],-1).detach();teacher=target.logits.detach();sync();collection=time.perf_counter()-start
 P,L=ids.shape[1],completed.shape[1]
 sync();start=time.perf_counter()
 if not torch.equal(teacher[0,P-1:L-1].argmax(-1),completed[0,P:]):raise AssertionError('fresh teacher labels disagree with actual response')
 sync();label_validation=time.perf_counter()-start
 sync();start=time.perf_counter();optimizer.zero_grad(set_to_none=True)
 loss,info=token_ttt(learner,aux,completed,teacher,P,3);loss.backward()
 norm=torch.nn.utils.clip_grad_norm_(params,.5)
 if not torch.isfinite(norm):raise FloatingPointError('nonfinite gradient')
 optimizer.step();sync();update=time.perf_counter()-start
 sync();start=time.perf_counter()
 with torch.no_grad():server.eagle_layer.load_state_dict(merged_state(learner,layers),strict=True);server.eagle_layer.reset_kv()
 sync();deployment=time.perf_counter()-start
 result=dict(teacher_collection_seconds=collection,update_seconds=update,deployment_seconds=deployment,
   diagnostic_label_validation_seconds=label_validation,loss=float(loss.detach()),gradient_norm=float(norm),gradient_clipped=bool(norm>.5),
   prompt_tokens=P,response_tokens=len(generated),sequence_tokens=L,fullBT_denominator=completed.numel(),
   known_response_counts=info['response_known_counts'],active_in_vocab_counts=info['active_counts'],loss_by_depth=info['losses'],
   oov_fraction_by_depth=[1-a/max(n,1) for a,n in zip(info['active_counts'],info['response_known_counts'])],label_alignment_exact=True)
 del target,aux,teacher,loss,completed
 return result


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 if a.output.exists():raise ValueError('fresh output required')
 m=json.loads(a.manifest.read_text());plan=json.loads(Path(m['prompt_plan']).read_text())
 for path,expected in m['source_sha256'].items():
  if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError('source changed after freeze')
 if hashlib.sha256(Path(m['prompt_plan']).read_bytes()).hexdigest()!=m['prompt_plan_sha256']:raise ValueError('prompt plan changed')
 a.output.mkdir(parents=True);(a.output/'manifest.json').write_text(a.manifest.read_text())
 result=dict(passed=False,manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),arms=[],output_equivalence=True,
             teacher_immutable=True,mappings_immutable=True,development_only=True)
 def save():
  temporary=a.output/'results.tmp.json';temporary.write_text(json.dumps(result,indent=2));temporary.replace(a.output/'results.json')
 try:
  torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
  torch.manual_seed(0);source=m['source_path'];models={x['role']:x['local_dir'] for x in m['models']}
  start=time.perf_counter();server=load_eagle3(source).from_pretrained(base_model_path=models['target'],eagle_model_path=models['draft'],
      torch_dtype=torch.float32,device_map={'':0},local_files_only=True,**m['tree']).eval()
  for p in server.base_model.parameters():p.requires_grad_(False)
  frozen={k:v.detach().cpu().clone() for k,v in server.eagle_layer.state_dict().items()}
  sync();result['common_loading_seconds']=time.perf_counter()-start
  validation_start=time.perf_counter();teacher_reference=server.base_model.lm_head.weight.detach().clone()
  mapping_reference=(server.eagle_layer.d2t.clone(),server.eagle_layer.t2d.clone());sync()
  result['diagnostic_snapshot_seconds']=time.perf_counter()-validation_start
  t=time.perf_counter();initial_target_fingerprint=parameter_fingerprint(server.base_model);sync()
  result['initial_full_target_parameter_sha256']=initial_target_fingerprint
  result['diagnostic_initial_target_fingerprint_seconds']=time.perf_counter()-t
  result['target_all_requires_grad_false']=all(not p.requires_grad for p in server.base_model.parameters())
  # Reuse sealed correctness references only; learner_update has no reference access.
  refs=json.loads(Path(m['reference_path']).read_text())
  if hashlib.sha256(Path(m['reference_path']).read_bytes()).hexdigest()!=m['reference_sha256']:raise ValueError('reference drift')
  result['common_reference_seconds']=0.;result['references_reused']=m['reference_path']
  reference_by_id={r['id']:r['tokens'] for r in refs}
  train_class=load_training_class(source);config=LlamaConfig.from_pretrained(models['draft'])
  teacher_pointers={p.untyped_storage().data_ptr() for p in server.base_model.parameters()}
  warmups=m['warmups'];initial_lora_hash=None
  for repetition,name in [(rep,mode) for rep,order in enumerate(m['orders']) for mode in order]:
   adaptive=name!='frozen';kind=name;lr=3e-4 if name in ['lora','hybrid'] else 1e-5 if adaptive else 0
   server.eagle_layer.load_state_dict(frozen,strict=True);server.eagle_layer.reset_kv()
   learner=None;layers={};params=[];optimizer=None;adaptive_setup=0.;initial_model=None
   sync();start=time.perf_counter()
   if adaptive:
    torch.manual_seed(0);learner=train_class(config).cuda().float().eval();learner.load_state_dict(frozen,strict=True)
    align_rope_to_deployed_config(learner)
    layers,params,groups=configure(learner,name)
    if any(p.untyped_storage().data_ptr() in teacher_pointers for p in params):raise AssertionError('trainable aliases target')
    optimizer=optimizer_for(groups,name)
    sync();adaptive_setup=time.perf_counter()-start
    t=time.perf_counter();initial_model={k:v.detach().cpu().clone() for k,v in learner.state_dict().items()};sync()
    initial_checkpoint_seconds=time.perf_counter()-t
    if kind in ['lora','hybrid']:
     digest=hashlib.sha256(b''.join(initial_model[k].numpy().tobytes() for k in sorted(initial_model) if k.endswith('.A') or k.endswith('.B'))).hexdigest()
     if initial_lora_hash is not None and digest!=initial_lora_hash:raise AssertionError('LoRA initial states differ')
     initial_lora_hash=digest
   else:initial_checkpoint_seconds=0.
   # Same four disposable warmup requests; restore exact parameters and fresh Adam afterward.
   sync();warm_start=time.perf_counter()
   for warm in warmups:
    ids=encode(server,warm);raw,_,_=generate(server,ids);tokens=useful(raw,ids.shape[1],64,server.tokenizer.eos_token_id)
    if adaptive:learner_update(server,learner,layers,params,optimizer,ids,tokens)
   sync();warmup_seconds=time.perf_counter()-warm_start
   reset_start=time.perf_counter()
   if adaptive:
    learner.load_state_dict(initial_model,strict=True);optimizer=optimizer_for(groups,name)
    if optimizer.state:raise AssertionError('optimizer not fresh after warmup')
   sync();reset_seconds=time.perf_counter()-reset_start
   sync();start=time.perf_counter()
   with torch.no_grad():server.eagle_layer.load_state_dict(merged_state(learner,layers) if adaptive else frozen,strict=True);server.eagle_layer.reset_kv()
   sync();initial_deploy=time.perf_counter()-start
   arm=dict(name=name,repetition=repetition,kind=kind,lr=lr,trainable_parameters=sum(p.numel() for p in params),trainable_bytes=sum(p.numel()*p.element_size() for p in params),
      adaptive_setup_seconds=adaptive_setup,initial_deployment_seconds=initial_deploy,warmup_seconds=warmup_seconds,
      experimental_reset_seconds=reset_seconds,experimental_initial_checkpoint_seconds=initial_checkpoint_seconds,
      independent_trainable_storage_verified=True,optimizer_initial_entries=len(optimizer.state) if adaptive else 0,rows=[])
   result['arms'].append(arm);save();print('ARM_START',repetition,name,flush=True)
   for index,prompt in enumerate(plan['prompts']):
    row_start=time.perf_counter();sync();t=time.perf_counter();ids=encode(server,prompt);sync();input_seconds=time.perf_counter()-t
    sync();t=time.perf_counter();raw,calls,accepted=generate(server,ids);sync();serving=time.perf_counter()-t
    tokens=useful(raw,ids.shape[1],64,server.tokenizer.eos_token_id);pid=prompt['split']+':'+str(prompt['index'])
    if tokens!=reference_by_id[pid]:result['output_equivalence']=False;raise AssertionError('target output mismatch at '+pid)
    row=dict(request=index,prompt_id=pid,domain='math' if prompt['split']=='gsm_train11' else 'sql',segment=0 if index<16 else 1 if index<48 else 2,
       served_version=index if adaptive else 0,useful_tokens=len(tokens),actual_generated_tokens=raw.shape[1]-ids.shape[1],token_ids=tokens,
       verification_calls=calls,accepted_draft_lengths=accepted,useful_tokens_per_call=len(tokens)/calls,
       input_preparation_seconds=input_seconds,serving_seconds=serving,teacher_collection_seconds=0.,update_seconds=0.,deployment_seconds=0.)
    if adaptive:row.update(learner_update(server,learner,layers,params,optimizer,ids,tokens));row['updated_version']=index+1
    sync();diagnostic_start=time.perf_counter()
    if not torch.equal(server.base_model.lm_head.weight,teacher_reference):result['teacher_immutable']=False;raise AssertionError('teacher mutated')
    if not torch.equal(server.eagle_layer.d2t,mapping_reference[0]) or not torch.equal(server.eagle_layer.t2d,mapping_reference[1]):
     result['mappings_immutable']=False;raise AssertionError('vocabulary mapping mutated')
    sync();row['diagnostic_integrity_seconds']=time.perf_counter()-diagnostic_start
    row['method_seconds']=sum(row[k] for k in ['input_preparation_seconds','serving_seconds','teacher_collection_seconds','update_seconds','deployment_seconds'])
    row['fully_instrumented_seconds']=time.perf_counter()-row_start;arm['rows'].append(row);save()
    if (index+1)%8==0:print('PROGRESS',name,index+1,flush=True)
   arm['useful_tokens']=sum(r['useful_tokens'] for r in arm['rows']);arm['verification_calls']=sum(r['verification_calls'] for r in arm['rows'])
   arm['useful_tokens_per_call']=arm['useful_tokens']/arm['verification_calls']
   arm['primary_method_seconds']=adaptive_setup+initial_deploy+sum(r['method_seconds'] for r in arm['rows'])
   arm['primary_tokens_per_second']=arm['useful_tokens']/arm['primary_method_seconds']
   arm['serving_seconds']=sum(r['serving_seconds'] for r in arm['rows']);arm['serving_tokens_per_second']=arm['useful_tokens']/arm['serving_seconds']
   arm['by_domain']={d:dict(useful_tokens=sum(r['useful_tokens'] for r in arm['rows'] if r['domain']==d),
     verification_calls=sum(r['verification_calls'] for r in arm['rows'] if r['domain']==d)) for d in ['math','sql']}
   if adaptive:
    sync();checkpoint_start=time.perf_counter();checkpoint_dir=Path('/tmp/online-modern-components-checkpoints')/(a.output.name+'_'+result['manifest_sha256'][:12]);checkpoint_dir.mkdir(parents=True,exist_ok=True)
    checkpoint_path=checkpoint_dir/(str(repetition)+'_'+name+'_final.pt')
    if checkpoint_path.exists():raise ValueError('refuse to overwrite prior checkpoint')
    with torch.no_grad():
     saved={key:p.detach().cpu().clone() for key,p in learner.named_parameters() if p.requires_grad}
     torch.save(saved,checkpoint_path)
    sync();arm['research_checkpoint_seconds']=time.perf_counter()-checkpoint_start;arm['final_checkpoint']=str(checkpoint_path)
    arm['final_checkpoint_bytes']=checkpoint_path.stat().st_size
    checksum=hashlib.sha256()
    with checkpoint_path.open('rb') as checkpoint_stream:
     for chunk in iter(lambda:checkpoint_stream.read(16*1024*1024),b''):checksum.update(chunk)
    arm['final_checkpoint_sha256']=checksum.hexdigest()
    del saved
    arm['final_model_parameter_sha256']=parameter_fingerprint(learner)
   t=time.perf_counter();arm['end_full_target_parameter_sha256']=parameter_fingerprint(server.base_model);sync()
   arm['diagnostic_end_target_fingerprint_seconds']=time.perf_counter()-t
   if arm['end_full_target_parameter_sha256']!=initial_target_fingerprint:
    result['teacher_immutable']=False;raise AssertionError('full target parameter fingerprint changed')
   if repetition==1:
    previous=next(x for x in result['arms'] if x['name']==name and x['repetition']==0)
    keys=['verification_calls','accepted_draft_lengths','token_ids','loss','gradient_norm','active_in_vocab_counts','known_response_counts','loss_by_depth']
    for before,after in zip(previous['rows'],arm['rows']):
     for key in keys:
      if before.get(key)!=after.get(key):raise AssertionError('replica trace differs '+name+' '+key)
    if previous.get('final_model_parameter_sha256')!=arm.get('final_model_parameter_sha256'):raise AssertionError('replica final model differs')
    arm['replica_trajectory_and_model_exact']=True
   save();print('ARM_DONE',name,arm['useful_tokens_per_call'],arm['primary_tokens_per_second'],flush=True)
   del initial_model,optimizer,learner,params,layers;gc.collect();torch.cuda.empty_cache()
  result['passed']=True;save()
 except Exception as error:
  import traceback
  result['failure']=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc());save();raise


if __name__=='__main__':main()

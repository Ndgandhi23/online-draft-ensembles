"""Two-request EAGLE3 full-draft token-only live feasibility with pre-learning gates."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,ast,gc,hashlib,json,time,types
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,LlamaConfig
from import_official import load_eagle3
from training_interface import load_training_class,add_adapters,merged_state,token_ttt,shift_left,known_response_mask,align_rope_to_deployed_config
from baseline import useful


def first_logits(model,aux,tokens):
 hidden=model.combine_hidden_states(aux);B,L,_=hidden.shape;pos=torch.arange(L,device=hidden.device)[None]
 attn=model.prepare_decoder_attention_mask(torch.ones(B,L,dtype=torch.bool,device=hidden.device),(B,L),hidden,0)
 out,_=model.encode_layers(model.embed_input_ids(shift_left(tokens)),hidden,[[],[]],attn,pos,True)
 return model.compute_logits(out),hidden,attn,pos


def official_loss_reference(source):
 path=Path(source)/'angelslim/compressor/speculative/train/trainer/eagle3_trainer.py'
 tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Eagle3Trainer')
 fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='draft_model_training_time_test');fn.decorator_list=[]
 namespace={'torch':torch,'nn':torch.nn,'padding':lambda t,left=True:shift_left(t) if not left else torch.cat([torch.zeros_like(t[:,:1]),t[:,:-1]],1)}
 exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(path),'exec'),namespace)
 return namespace[fn.name]


def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise ValueError('fresh output required')
 m=json.loads(a.manifest.read_text());root=Path(__file__).resolve().parent
 for name,h in m['runner_sha256'].items():
  if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:raise ValueError('source changed')
 result=dict(manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),passed=False,arms=[],validation={})
 def save():a.output.write_text(json.dumps(result,indent=2))
 try:
  torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(0)
  source=m['source_path'];paths={x['role']:x['local_dir'] for x in m['models']};start=time.perf_counter()
  server=load_eagle3(source).from_pretrained(base_model_path=paths['target'],eagle_model_path=paths['draft'],
      torch_dtype=torch.float32,device_map={'':0},local_files_only=True,**m['tree']).eval()
  for param in server.base_model.parameters():param.requires_grad_(False)
  torch.cuda.synchronize();result['server_loading_seconds']=time.perf_counter()-start
  actual=torch.arange(32000,device='cuda')+server.eagle_layer.d2t
  torch.testing.assert_close(actual,server.eagle_layer.t2d.nonzero().flatten(),rtol=0,atol=0)
  result['validation']['vocabulary_column_order_exact']=True
  with torch.no_grad():
   selected_rows=server.base_model.lm_head.weight[actual]
   draft_rows=server.eagle_layer.lm_head.weight
   result['validation']['draft_lm_vs_teacher_rows']=dict(bitwise_equal=torch.equal(selected_rows,draft_rows),
       max_abs=float((selected_rows-draft_rows).abs().max()),relative_l2=float((selected_rows-draft_rows).norm()/selected_rows.norm()))
  del selected_rows
  # Frozen requests establish same-target output references, with no updates.
  frozen_rows=[];completed_records=[]
  for prompt in m['prompts']:
   c=m['chat_template'];text=server.tokenizer.apply_chat_template(prompt['messages'],tokenize=False,
       add_generation_prompt=c['add_generation_prompt'],enable_thinking=c['enable_thinking'])
   ids=server.tokenizer(text,return_tensors='pt',add_special_tokens=False).input_ids.cuda()
   torch.cuda.synchronize();start=time.perf_counter();output=server.eagle_generate(ids,max_new_tokens=63,max_length=512);torch.cuda.synchronize()
   seconds=time.perf_counter()-start;generated=useful(output,ids.shape[1],64,server.tokenizer.eos_token_id)
   ref=server.naive_generate(ids,max_new_tokens=63,max_length=512)
   if generated!=useful(ref,ids.shape[1],64,server.tokenizer.eos_token_id):raise AssertionError('frozen target mismatch')
   frozen_rows.append(dict(prompt_id=prompt['id'],tokens=generated,serving_seconds=seconds));completed_records.append((ids,generated))
  result['arms'].append(dict(arm='frozen',rows=frozen_rows));save()
  # Validate custom selected tuple against the actual standard full HF tuple.
  ids,generated=completed_records[0];completed=torch.cat([ids,torch.tensor([generated],device='cuda')],1)
  server.base_model.model.tree_mask=None
  captured={};hooks=[]
  for layer_index in [1,13,24]:
   def capture(module,args,out,index=layer_index):captured[index]=(out[0] if isinstance(out,tuple) else out).detach()
   hooks.append(server.base_model.model.layers[layer_index].register_forward_hook(capture))
  with torch.no_grad():custom=server.base_model(completed,output_hidden_states=True,use_cache=False)
  for hook in hooks:hook.remove()
  standard=AutoModelForCausalLM.from_pretrained(paths['target'],dtype=torch.float32,device_map={'':0},
       local_files_only=True,attn_implementation='eager').eval()
  with torch.no_grad():full=standard(completed,output_hidden_states=True,use_cache=False)
  errors=[]
  for custom_index,hf_index in enumerate([2,14,25]):
   selected=custom.hidden_states[custom_index];expected=full.hidden_states[hf_index]
   delta=(selected-expected).float();relative=float(delta.norm()/expected.float().norm())
   raw_layer=[1,13,24][custom_index];exact=torch.equal(selected,captured[raw_layer])
   stats=dict(raw_layer=raw_layer,hf_tuple=hf_index,hook_bitwise_equal=exact,max_abs=float(delta.abs().max()),relative_l2=relative,
              abs_quantiles=torch.quantile(delta.abs().flatten(),torch.tensor([.95,.99,.999],device='cuda')).tolist(),
              old_tolerance_mismatch_count=int((delta.abs()>(.0002+.0002*expected.abs())).sum()))
   errors.append(stats)
   if not exact or relative>=1e-5 or stats['max_abs']>=1e-3:raise AssertionError('revised layer diagnostic gate failed')
  result['validation']['layer_selection']=dict(raw_decoder_outputs=[1,13,24],standard_tuple=[2,14,25],per_layer=errors,diagnostic_gate='exactrawhook+HFrelativeL2<1e-5/maxabs<1e-3')
  del standard,full;gc.collect();torch.cuda.empty_cache()
  start=time.perf_counter();train_class=load_training_class(source);config=LlamaConfig.from_pretrained(paths['draft'])
  learner=train_class(config).cuda().float().eval();learner.load_state_dict(server.eagle_layer.state_dict(),strict=True)
  result['validation']['training_inference_checkpoint_strict']=True
  result['validation']['rope_compatibility_adjustment']=align_rope_to_deployed_config(learner)
  aux=torch.cat(custom.hidden_states[:3],-1).detach();teacher=custom.logits.detach()
  with torch.no_grad():
   train_logits,_,_,_=first_logits(learner,aux,completed);server.eagle_layer.tree_mask=None
   raw=server.eagle_layer(aux,shift_left(completed),use_cache=False)[0]
   inference_logits=server.eagle_layer.lm_head(server.eagle_layer.norm(raw)).float()
   torch.testing.assert_close(train_logits,inference_logits,rtol=2e-4,atol=2e-4)
  result['validation']['first_depth_logits_max_abs']=float((train_logits-inference_logits).abs().max())
  del train_logits,inference_logits,raw
  for p in learner.parameters():p.requires_grad_(True)
  for p in learner.embed_tokens.parameters():p.requires_grad_(False)
  layers={};params=[p for p in learner.parameters() if p.requires_grad]
  teacher_pointers={p.data_ptr() for p in server.base_model.parameters()}
  deployment_pointers={p.data_ptr() for p in server.eagle_layer.parameters()}
  if any(p.data_ptr() in teacher_pointers|deployment_pointers for p in params):raise AssertionError('trainable storage aliases target/deployed draft')
  result['validation']['independent_trainable_storage']=True
  result['trainable_parameters']=sum(p.numel() for p in params)
  result['trainable_bytes']=sum(p.numel()*p.element_size() for p in params)
  # The unmodified shipped objective body receives the same explicit valid mask.
  ours,info=token_ttt(learner,aux,completed,teacher,ids.shape[1],3)
  ours_grads=torch.autograd.grad(ours,params)
  hidden=learner.combine_hidden_states(aux);B,L,_=hidden.shape;pos=torch.arange(L,device='cuda')[None]
  attn=learner.prepare_decoder_attention_mask(torch.ones(B,L,dtype=torch.bool,device='cuda'),(B,L),hidden,0)
  stub=types.SimpleNamespace(draft_model=learner,length=3,_train_pending_log={},_train_pending_log_count=0)
  ref=official_loss_reference(source)(stub,shift_left(completed),hidden,attn,pos,shift_left(teacher),known_response_mask(L,ids.shape[1],device=hidden.device),'train')
  ref_grads=torch.autograd.grad(ref,params)
  torch.testing.assert_close(ours,ref,rtol=1e-6,atol=1e-6)
  for x,y in zip(ours_grads,ref_grads):torch.testing.assert_close(x,y,rtol=3e-4,atol=3e-5)
  result['validation']['official_objective_and_full_draft_gradient_parity']=True
  del custom,aux,teacher,ours,ref,ours_grads,ref_grads,hidden,attn;gc.collect();torch.cuda.empty_cache()
  optimizer=torch.optim.AdamW(params,lr=3e-5,betas=(.9,.95),weight_decay=0)
  teacher_reference=server.base_model.lm_head.weight.detach().clone();torch.cuda.synchronize()
  result['training_setup_and_validation_seconds']=time.perf_counter()-start;adaptive=[];save()
  for index,prompt in enumerate(m['prompts']):
   ids,_=completed_records[index]
   torch.cuda.synchronize();start=time.perf_counter();output=server.eagle_generate(ids,max_new_tokens=63,max_length=512);torch.cuda.synchronize()
   serving=time.perf_counter()-start;generated=useful(output,ids.shape[1],64,server.tokenizer.eos_token_id)
   reference=server.naive_generate(ids,max_new_tokens=63,max_length=512)
   if generated!=useful(reference,ids.shape[1],64,server.tokenizer.eos_token_id):raise AssertionError('adaptive target mismatch')
   completed=torch.cat([ids,torch.tensor([generated],device='cuda')],1)
   server.base_model.model.tree_mask=None;torch.cuda.synchronize();start=time.perf_counter()
   with torch.no_grad():target=server.base_model(completed,output_hidden_states=True,use_cache=False)
   aux=torch.cat(target.hidden_states[:3],-1).detach();teacher=target.logits.detach();torch.cuda.synchronize();collection=time.perf_counter()-start
   P=ids.shape[1];L=completed.shape[1]
   if not torch.equal(teacher[0,P-1:L-1].argmax(-1),completed[0,P:]):raise AssertionError('actual live label mismatch')
   # Pre-learning/next-version export parity, always prior to this request's step.
   with torch.no_grad():
    train_logits,_,_,_=first_logits(learner,aux,completed);server.eagle_layer.tree_mask=None
    raw=server.eagle_layer(aux,shift_left(completed),use_cache=False)[0]
    deployed=server.eagle_layer.lm_head(server.eagle_layer.norm(raw)).float()
    torch.testing.assert_close(train_logits,deployed,rtol=2e-4,atol=2e-4)
   torch.cuda.synchronize();start=time.perf_counter();optimizer.zero_grad(set_to_none=True)
   loss,info=token_ttt(learner,aux,completed,teacher,P,3);loss.backward()
   norm=torch.nn.utils.clip_grad_norm_(params,.5)
   if not torch.isfinite(norm):raise FloatingPointError('nonfinite LoRA gradients')
   optimizer.step();torch.cuda.synchronize();update=time.perf_counter()-start
   start=time.perf_counter()
   with torch.no_grad():server.eagle_layer.load_state_dict(merged_state(learner,layers),strict=True);server.eagle_layer.reset_kv()
   torch.cuda.synchronize();deployment=time.perf_counter()-start
   if not torch.equal(server.base_model.lm_head.weight,teacher_reference):raise AssertionError('teacher mutated')
   if not torch.equal(torch.arange(32000,device='cuda')+server.eagle_layer.d2t,actual):raise AssertionError('vocabulary map mutated')
   with torch.no_grad():
    current,_,_,_=first_logits(learner,aux,completed);server.eagle_layer.tree_mask=None
    raw_current=server.eagle_layer(aux,shift_left(completed),use_cache=False)[0]
    projected=server.eagle_layer.lm_head(server.eagle_layer.norm(raw_current)).float()
    torch.testing.assert_close(current,projected,rtol=2e-4,atol=2e-4)
   del current,raw_current,projected
   adaptive.append(dict(request=index,prompt_id=prompt['id'],tokens=generated,served_version=index,updated_version=index+1,
       serving_seconds=serving,teacher_collection_seconds=collection,update_seconds=update,deployment_seconds=deployment,
       loss=float(loss.detach()),gradient_norm=float(norm),gradient_clipped=bool(norm>.5),fullBT_denominator=int(completed.numel()),label_alignment_exact=True,export_parity=True,**info))
   result['arms']=[r for r in result['arms'] if r['arm']!='head']+[dict(arm='head',rows=adaptive)]
   save();print('MODERN_TRAIN_REQUEST',index,'PASS',flush=True)
   del target,aux,teacher,train_logits,raw,deployed,loss
  result['passed']=True;save()
 except Exception as error:
  import traceback
  result['failure']=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc());save();raise


if __name__=='__main__':main()

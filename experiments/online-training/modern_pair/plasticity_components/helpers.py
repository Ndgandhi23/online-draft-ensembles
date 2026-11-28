"""Readonly reuse of validated baseline mechanics; component-specific setup."""
import importlib.util,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from transformers import LlamaConfig
from training_interface import load_training_class,align_rope_to_deployed_config,merged_state,shift_left
from configure import configure,optimizer_for
spec=importlib.util.spec_from_file_location('validated_plasticity_baseline',ROOT/'plasticity_64/run.py')
BASE=importlib.util.module_from_spec(spec);spec.loader.exec_module(BASE)
encode,generate,learner_update,parameter_fingerprint=BASE.encode,BASE.generate,BASE.learner_update,BASE.parameter_fingerprint


def sync():torch.cuda.synchronize()


def create_learner(server,frozen,draft_path,source,name):
 torch.manual_seed(0);sync();start=time.perf_counter()
 model=load_training_class(source)(LlamaConfig.from_pretrained(draft_path)).cuda().float().eval()
 model.load_state_dict(frozen,strict=True);align_rope_to_deployed_config(model)
 layers,params,groups=configure(model,name);optimizer=optimizer_for(groups,name)
 target_storage={p.untyped_storage().data_ptr() for p in server.base_model.parameters()}
 if any(p.untyped_storage().data_ptr() in target_storage for p in params):raise AssertionError('trainable aliases target storage')
 sync();return model,layers,params,groups,optimizer,time.perf_counter()-start


def restore_and_deploy(server,model,layers,groups,name,initial):
 sync();start=time.perf_counter();model.load_state_dict(initial,strict=True);optimizer=optimizer_for(groups,name)
 if optimizer.state:raise AssertionError('Adam state not fresh')
 sync();reset=time.perf_counter()-start
 sync();start=time.perf_counter()
 with torch.no_grad():server.eagle_layer.load_state_dict(merged_state(model,layers),strict=True);server.eagle_layer.reset_kv()
 sync();return optimizer,reset,time.perf_counter()-start


def model_logits(model,aux,tokens):
 hidden=model.combine_hidden_states(aux);B,L,_=hidden.shape;pos=torch.arange(L,device=hidden.device)[None]
 attn=model.prepare_decoder_attention_mask(torch.ones(B,L,dtype=torch.bool,device=hidden.device),(B,L),hidden,0)
 out,_=model.encode_layers(model.embed_input_ids(shift_left(tokens)),hidden,[[],[]],attn,pos,True)
 return model.compute_logits(out)


def check_export(server,model,tokens):
 server.base_model.model.tree_mask=None
 with torch.no_grad():
  target=server.base_model(tokens,output_hidden_states=True,use_cache=False)
  aux=torch.cat(target.hidden_states[:3],-1);pred=model_logits(model,aux,tokens)
  server.eagle_layer.tree_mask=None;raw=server.eagle_layer(aux,shift_left(tokens),use_cache=False)[0]
  actual=server.eagle_layer.lm_head(server.eagle_layer.norm(raw)).float()
  torch.testing.assert_close(pred,actual,rtol=2e-4,atol=2e-4)
 return float((pred-actual).abs().max())

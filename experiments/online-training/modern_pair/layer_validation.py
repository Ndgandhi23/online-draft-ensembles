"""Read-only raw-layer semantics and cross-implementation fp32 difference probe."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from import_official import load_eagle3
root=Path(__file__).resolve().parent;m=json.loads((root/'training_smoke_manifest.json').read_text());paths={r['role']:r['local_dir'] for r in m['models']}
load_eagle3(m['source_path'])
from angelslim.compressor.speculative.inference.models.eagle3.eagle3_model import ModelLoader
custom=ModelLoader.load_base_model(paths['target'],torch_dtype=torch.float32,device_map={'':0},local_files_only=True).eval()
standard=AutoModelForCausalLM.from_pretrained(paths['target'],dtype=torch.float32,device_map={'':0},attn_implementation='eager',local_files_only=True).eval()
cp=dict(custom.named_parameters());sp=dict(standard.named_parameters())
assert set(cp)==set(sp)
assert all(torch.equal(cp[k],sp[k]) for k in cp)
baseline=json.loads((root/'baseline_results_v2.json').read_text())['rows'][0]
ids=torch.tensor([baseline['input_token_ids']+baseline['runs'][0]['token_ids']],device='cuda')
captured={};hooks=[]
for i in [1,13,24]:
 def hook(module,args,out,index=i):captured[index]=(out[0] if isinstance(out,tuple) else out).detach()
 hooks.append(custom.model.layers[i].register_forward_hook(hook))
with torch.no_grad():c=custom(ids,output_hidden_states=True,use_cache=False);s=standard(ids,output_hidden_states=True,use_cache=False)
for h in hooks:h.remove()
rows=[]
for selected,(layer,hf) in enumerate(zip([1,13,24],[2,14,25])):
 a,b=c.hidden_states[selected],s.hidden_states[hf];diff=(a-b).float()
 rows.append(dict(raw_layer=layer,hf_tuple=hf,selected_matches_hook_bitwise=torch.equal(a,captured[layer]),
      max_abs=float(diff.abs().max()),relative_l2=float(diff.norm()/b.float().norm()),
      mismatch_count_at_previous_tolerance=int((diff.abs()>(.0002+.0002*b.abs())).sum()),elements=a.numel()))
result=dict(read_only=True,training_steps=0,parameters_bitwise_equal=True,layers=rows,
            teacher_greedy_argmax_agreement=float((c.logits.argmax(-1)==s.logits.argmax(-1)).float().mean()),
            note='Same fp32 checkpoint parameters, exact hook semantic indices; cross-implementation arithmetic differences quantified, no tolerance silently changed.')
(root/'layer_validation_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

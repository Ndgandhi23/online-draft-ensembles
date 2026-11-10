"""Read-only proof of official train/deploy RoPE configuration discrepancy."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import json
from pathlib import Path
import torch
from transformers import LlamaConfig
from import_official import load_eagle3
from training_interface import load_training_class,shift_left
from training_smoke import first_logits
r=Path(__file__).resolve().parent;m=json.loads((r/'training_smoke_manifest_v2.json').read_text());paths={x['role']:x['local_dir'] for x in m['models']}
server=load_eagle3(m['source_path']).from_pretrained(base_model_path=paths['target'],eagle_model_path=paths['draft'],
    torch_dtype=torch.float32,device_map={'':0},local_files_only=True,**m['tree']).eval()
cls=load_training_class(m['source_path']);config=LlamaConfig.from_pretrained(paths['draft']);train=cls(config).cuda().float().eval()
train.load_state_dict(server.eagle_layer.state_dict(),strict=True)
b=json.loads((r/'baseline_results_v2.json').read_text())['rows'][0];ids=torch.tensor([b['input_token_ids']+b['runs'][0]['token_ids']],device='cuda')
with torch.no_grad():
 target=server.base_model(ids,output_hidden_states=True,use_cache=False);aux=torch.cat(target.hidden_states[:3],-1)
 raw=server.eagle_layer(aux,shift_left(ids),use_cache=False)[0];reference=server.eagle_layer.lm_head(server.eagle_layer.norm(raw))
 before=first_logits(train,aux,ids)[0]
 oldbase=train.midlayer.self_attn.rotary_emb.base
 rotary=type(train.midlayer.self_attn.rotary_emb)(config.head_dim,max_position_embeddings=config.max_position_embeddings,base=config.rope_theta).cuda()
 train.midlayer.self_attn.rotary_emb=rotary
 after=first_logits(train,aux,ids)[0]
 torch.testing.assert_close(after,reference,rtol=2e-4,atol=2e-4)
 result=dict(training_steps=0,config_rope_theta=config.rope_theta,shipped_training_rope_base=oldbase,
   deployment_rope_base=server.eagle_layer.midlayer.self_attn.rotary_emb.base,
   original_max_abs=float((before-reference).abs().max()),aligned_max_abs=float((after-reference).abs().max()),
   aligned_relative_l2=float((after-reference).norm()/reference.norm()),parity_after_alignment=True,
   note='Read-only local parameter-free rotary reconstruction follows deployed config; no checkpoint or official source edited.')
(r/'rope_validation_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

"""Diagnose deterministic greedy divergence; no timing benchmark."""
import argparse,json,os,sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import torch
from adapter_export import export_state
from live_eval import target_greedy,useful_tokens


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--upstream',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 if a.output.exists():raise ValueError('fresh output required')
 sys.path.insert(0,str(a.upstream))
 import eagle.model.ea_model as ea
 from eagle.model.utils import reset_tree_mode
 root=Path(__file__).resolve().parents[1]/'MoEficationSetUp/cache'
 model=ea.EaModel.from_pretrained(base_model_path=str(root/'vicuna'),ea_model_path=str(root/'eagle_head'),torch_dtype=torch.float16,local_files_only=True).cuda().eval()
 public=torch.load(root/'eagle_head/pytorch_model.bin',map_location='cpu',weights_only=True)
 ck=torch.load(root/'ckpt/e9_T1_12k.pt',map_location='cpu',weights_only=True)
 model.ea_layer.load_state_dict(export_state(public,ck),strict=True)
 prompt='USER: Write a Python function that returns the square of an integer. ASSISTANT:'
 ids=model.tokenizer(prompt,return_tensors='pt').input_ids.cuda()
 with torch.inference_mode():
  target=target_greedy(model,ids,64)
  for naive in model.naive_generate(ids,max_steps=64):pass
  calls=[]
  original=ea.evaluate_posterior
  def traced(logits,candidates,*args,**kwargs):
   result=original(logits,candidates,*args,**kwargs)
   best,accept=result[:2];k=int(best);n=int(accept)
   vals,tokens=logits[k].float().topk(5,-1)
   calls.append(dict(candidates=candidates[k].tolist(),accepted=n,top_ids=tokens.tolist(),top_logits=vals.tolist()))
   return result
  ea.evaluate_posterior=traced
  speculative=model.eagenerate(ids,max_new_tokens=63)
  out={k:useful_tokens(v,ids.shape[1],64,model.tokenizer.eos_token_id) for k,v in [('target',target),('official_naive',naive),('speculative',speculative)]}
  differences={k:[i for i,(x,y) in enumerate(zip(out['target'],v)) if x!=y] for k,v in out.items()}
  first=differences['speculative'][0] if differences['speculative'] else None
  diagnostic={}
  if first is not None:
   prefix=torch.cat([ids,torch.tensor([out['target'][:first]],device='cuda')],-1)
   reset_tree_mode(model)
   full=model.base_model(prefix,use_cache=False).logits[0,-1].float()
   vals,tokens=full.topk(5)
   # Recreate the exact incremental target path and capture the shared-prefix logits.
   model.current_length_data.zero_();reset_tree_mode(model)
   step=model.base_model(ids,past_key_values=model.past_key_values,use_cache=True)
   for token in out['target'][:first]:
    step=model.base_model(torch.tensor([[token]],device='cuda'),past_key_values=model.past_key_values,use_cache=True)
   inc=step.logits[0,-1].float();iv,it=inc.topk(5)
   diagnostic=dict(position=first,target_token=out['target'][first],speculative_token=out['speculative'][first],
       full_prefill_top_ids=tokens.tolist(),full_prefill_top_logits=vals.tolist(),incremental_top_ids=it.tolist(),incremental_top_logits=iv.tolist(),
       max_logit_path_diff=float((inc-full).abs().max()),incremental_top2_margin=float(iv[0]-iv[1]),
       full_prefill_top2_margin=float(vals[0]-vals[1]))
  a.output.write_text(json.dumps(dict(prompt=prompt,outputs=out,differences=differences,diagnostic=diagnostic,tree_cycles=calls,
      caveat='Official fp16 custom target; cache-free full-prefill and incremental arithmetic can differ. No speed conclusion.'),indent=2))


if __name__=='__main__':main()

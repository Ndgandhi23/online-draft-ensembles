"""Old-data forward/backward feasibility only. Never performs an optimizer step."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json
from pathlib import Path
import statistics
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'MoEficationSetUp/code'))
import e3_views as e3
import e6_sim as sim
from e11_lora import LoraHead,load_trunk
from optimizer_study import digest_file
from rooted_rollout import rooted_unroll,parallel_unroll_pairs,pair_loss


def main():
 torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
 output=Path('experiments/online-training/results/rooted_rollout/feasibility_v1.json')
 if output.exists():raise ValueError('fresh feasibility output required')
 old=json.load(open('experiments/online-training/results/output_study/budget_extension_seed0_v1/manifest.json'))
 def response_count(item):
  m=e3.split(item[0]).meta;i=item[1];return int(m['hi'][i])-int(m['lo'][i])
 items=[tuple(item) for item in old['streams']['mathsql'] if item[0]=='gsm_train11']
 item=max(items,key=response_count);sp=e3.split(item[0]);i=item[1];m=sp.meta
 off,L=int(m['off'][i]),int(m['len'][i]);f=sp.layer('final')[off:off+L].cuda().float();tk=m['tok'][off:off+L].cuda().long()
 lo,hi=int(m['lo'][i]),int(m['hi'][i]);end=min(hi-2,L-4)
 eligible=torch.arange(lo,end,device='cuda');roots=eligible[torch.linspace(0,len(eligible)-1,min(64,len(eligible)),device='cuda').long()]
 lh=LoraHead(load_trunk('T1k12'),r=8,K=1,seed=0);lh.set_active(0);lh.head.eval()
 initial=lh.get_state(0);lm=torch.load(Path(e3.CACHE)/'lm_head.pt',map_location='cuda',weights_only=True).float()
 prefix,step=getattr(sim.prefix,'__wrapped__',None),getattr(sim.step,'__wrapped__',None)
 assert prefix is not None and step is not None
 rollout=rooted_unroll(lh.head,f,tk,roots,3)
 with torch.no_grad():
  kp,vp,outall=sim.prefix(lh.head,f[:-1],tk[1:]);h=outall[roots];reference=[h];keys=[];values=[]
  for depth in (2,3):
   h,k,v=sim.step(lh.head,kp,vp,roots,h,tk[roots+depth],roots+depth-1,keys,values);keys.append(k);values.append(v);reference.append(h)
 parity=[float((a-b).abs().max()) for a,b in zip(rollout.outputs,reference)]
 assert max(parity)<1e-3,parity
 same_root=rooted_unroll(lh.head,f,tk,torch.tensor([0],device='cuda'),3)
 same_parallel=parallel_unroll_pairs(lh.head,f,tk,torch.tensor([0],device='cuda'),3)
 anchored_parity=[float((a-b).abs().max().detach()) for a,b in zip(same_root.outputs,same_parallel.outputs)]
 assert max(anchored_parity)<1e-3,anchored_parity
 # Deepest loss ONLY verifies gradient from depth3 back into both ancestors.
 rollout.outputs[0].retain_grad();rollout.outputs[1].retain_grad()
 deepest=type(rollout)([rollout.outputs[-1]],[rollout.targets[-1]],[rollout.token_labels[-1]])
 loss,_=pair_loss(deepest,lm);loss.backward()
 gradient=dict(root_prediction_norm=float(rollout.outputs[0].grad.norm()),depth2_prediction_norm=float(rollout.outputs[1].grad.norm()),prefix_k_requires_grad=rollout.prefix_kv[0].requires_grad,prefix_v_requires_grad=rollout.prefix_kv[1].requires_grad,
               parameter_gradient_norm=float(torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in lh.params(0) if p.grad is not None]))))
 assert gradient['root_prediction_norm']>0 and gradient['depth2_prediction_norm']>0
 assert not gradient['prefix_k_requires_grad'] and not gradient['prefix_v_requires_grad']
 parallel=parallel_unroll_pairs(lh.head,f,tk,roots,3)
 difference=[]
 for a,b in zip(rollout.outputs,parallel.outputs):
  difference.append(dict(relative_feature_l2=float(((a-b).norm()/a.norm()).detach()),max_absolute=float((a-b).abs().max().detach()),greedy_logit_agreement=float((torch.nn.functional.linear(a.detach(),lm).argmax(-1)==torch.nn.functional.linear(b.detach(),lm).argmax(-1)).float().mean())))
 del rollout,parallel,same_root,same_parallel,deepest,loss
 timings=[]
 for count in (16,32,64):
  selected=eligible[torch.linspace(0,len(eligible)-1,min(count,len(eligible)),device='cuda').long()]
  for name,fn in [('parallel',parallel_unroll_pairs),('rooted',rooted_unroll)]:
   measured=[];losses=[];norms=[]
   for repeat in range(5):
    for p in lh.params(0):p.grad=None
    torch.cuda.synchronize();start=time.perf_counter()
    with torch.autocast('cuda',dtype=torch.bfloat16):
     result=fn(lh.head,f,tk,selected,3);loss,_=pair_loss(result,lm)
    loss.backward();torch.cuda.synchronize();elapsed=time.perf_counter()-start
    norm=float(torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in lh.params(0) if p.grad is not None])))
    assert torch.isfinite(loss) and norm>0
    if repeat:measured.append(elapsed);losses.append(float(loss.detach()));norms.append(norm)
    del result,loss
   timings.append(dict(mode=name,roots=len(selected),loss_pairs=3*len(selected),full_context_tokens=L-1,seconds=measured,median_seconds=statistics.median(measured),losses=losses,gradient_norms=norms))
 assert all(torch.equal(lh.get_state(0)[name],value) for name,value in initial.items())
 result=dict(item=item,length=L,response_positions=hi-lo,roots=roots.tolist(),horizon=3,zero_update_forced_teacher_path_max_absolute_by_depth=parity,root0_parallel_context_max_absolute_by_depth=anchored_parity,deepest_only_gradient=gradient,rooted_vs_parallel_by_depth=difference,timings=timings,
             optimizer_updates=0,parameters_bitwise_unchanged=True,source_sha256={str(p):digest_file(p) for p in [Path(__file__),Path(__file__).with_name('rooted_rollout.py'),Path(sim.__file__)]},
             caveats=['Training-feasibility forward/backward only on consumed old training IDs; no study orqualityclaim.',
                      'Rootedteacher-forcedacceptedpath, not fullyonpolicytokenrollout. CachedprefixKV detached forlatersteps; rootretainsitsownprefixforwardgradient.',
                      'HASS alreadyalignstrainingattentioncontexts; thisisfidelity/baselinecontrol andrequiresofficialHASSmaskcomparison beforeanynewmethodclaim.'])
 output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()

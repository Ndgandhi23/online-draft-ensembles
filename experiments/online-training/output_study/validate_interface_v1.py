import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'experiments/online-training'))
sys.path.insert(0,str(Path.cwd()/'experiments/MoEficationSetUp/code'))
import torch
import e3_views as e3
import e6_sim as sim
from output_study import DraftProjection,teacher_probabilities,calibration_loss,run_chain_projected
from e11_lora import load_trunk
torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
head=load_trunk('T1k12');lm=torch.load(Path(e3.CACHE)/'lm_head.pt',map_location='cuda',weights_only=True).float();original=lm.clone()
sp=e3.split('gsm_train11');i=next(i for i in range(len(sp.meta['len'])) if bool(sp.meta['exact'][i]) and int(sp.meta['len'][i])<=512 and int(sp.meta['lo'][i])<int(sp.meta['len'][i])-7)
f,tk,js,teach=sim.seq_data(sp.meta,sp.layer('final'),i);js=js[:16];teach=teach[:16]
pref=sim.prefix(head,f[:-1],tk[1:]);base=sim.run_chain(head,lm,pref,js,teach);lo=int(sp.meta['lo'][i]);n=min(5,len(f)-lo-1)
features=pref[2][lo:lo+n].detach();target=f[lo+1:lo+n+1];q=teacher_probabilities(target,lm)
checks=[]
for mode,lr in [('bias',.01),('lowrank',.0003)]:
 projection=DraftProjection(lm,mode=mode,rank=4)
 ids=run_chain_projected(head,projection.scoring_projection(),pref,js,step_fn=sim.step)
 assert torch.equal(ids,base)
 optimizer=torch.optim.AdamW(projection.parameters(),lr=lr,betas=(.9,.95),weight_decay=0)
 loss=calibration_loss([features],q,projection);loss.backward();norm=torch.nn.utils.clip_grad_norm_(projection.parameters(),.5);assert torch.isfinite(norm);optimizer.step()
 assert torch.equal(lm,original);assert torch.equal(teacher_probabilities(target,lm),q);assert all(p.grad is None for p in head.parameters())
 tau=1+(ids[:,:,0]==teach).long().cumprod(1).sum(1)
 checks.append(dict(mode=mode,parameters=sum(p.numel() for p in projection.parameters()),zero_ids_exact_match=True,teacher_weight_and_targets_exact_after_update=True,head_gradients_none=True,finite_update=True,loss=float(loss.detach()),gradient_norm=float(norm),starts=len(js),initial_chain_tau=float(tau.float().mean())))
output=Path('experiments/online-training/results/output_study/interface_validation_gpu_v1.json')
with output.open('x') as out:json.dump(dict(item=['gsm_train11',i],gpu=torch.cuda.get_device_name(),checks=checks,scope='Read-only baseline comparison plus one tiny interface update per temporary adapter; no research stage launched.'),out,indent=2)
print(json.dumps(checks))

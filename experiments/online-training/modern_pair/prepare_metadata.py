"""Pin public model revisions and retrieve metadata only, not weights."""
import json
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download

root=Path('/tmp/online-modern-pair');root.mkdir(parents=True,exist_ok=True)
api=HfApi();records=[]
for role,repo in [('target','Qwen/Qwen3-1.7B'),('draft','AngelSlim/Qwen3-1.7B_eagle3')]:
 info=api.model_info(repo,files_metadata=True)
 files=[]
 for file in info.siblings:
  lfs=getattr(file,'lfs',None)
  files.append(dict(name=file.rfilename,size=getattr(file,'size',None),sha256=getattr(lfs,'sha256',None)))
 local=root/role
 for name in ['config.json','README.md','LICENSE','generation_config.json','tokenizer_config.json']:
  if any(f['name']==name for f in files):hf_hub_download(repo,name,revision=info.sha,local_dir=local)
 records.append(dict(role=role,model_id=repo,revision=info.sha,local_dir=str(local),
                     license=(info.card_data or {}).get('license'),files=files))
out=Path(__file__).with_name('metadata.json')
if out.exists():raise ValueError('metadata exists')
out.write_text(json.dumps(dict(models=records,weights_downloaded=False),indent=2))
print(out,flush=True)

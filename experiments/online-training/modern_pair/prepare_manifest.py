"""Freeze modern frozen-baseline metadata, checksums and chat settings."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
meta=json.loads((root/'metadata.json').read_text());source=Path('/tmp/online-angelslim-upstream')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
for model in meta['models']:
 local=Path(model['local_dir']);model['local_files']={}
 for p in local.iterdir():
  if p.is_file():
   actual=sha(p);expected=next((f['sha256'] for f in model['files'] if f['name']==p.name),None)
   if expected and actual!=expected:raise ValueError('remote checksum mismatch '+str(p))
   model['local_files'][p.name]=dict(size=p.stat().st_size,sha256=actual,remote_lfs_verified=bool(expected))
m=dict(models=meta['models'],source_url='https://github.com/Tencent/AngelSlim',
 source_commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),source_path=str(source),
 source_license='Apache-2.0 in inference file headers',source_patches=[],
 namespace_bootstrap='Bypass speculative package __init__ eager optional benchmark/train imports; inference code unmodified',
 source_sha256={str(p.relative_to(source)):sha(p) for p in (source/'angelslim/compressor/speculative/inference').rglob('*.py')},
 prompts=[dict(id='modern_math',messages=[dict(role='user',content='What is 17 plus 28? Explain briefly.')]),
          dict(id='modern_code',messages=[dict(role='user',content='Write a Python function that returns the square of an integer.')])],
 chat_template=dict(add_generation_prompt=False,enable_thinking=False,tokenize=False,add_special_tokens=False,
   rationale='Matches pinned official AngelSlim PyTorch benchmark process_conversation_turn'),
 tokens=64,dtype='float32',max_length=512,tree=dict(total_token=60,depth=7,top_k=10,threshold=1.0),
 purpose='Frozen EAGLE3 correctness/load feasibility; no adaptation or performance claim',
 runner_sha256={p.name:sha(p) for p in [root/'baseline.py',root/'import_official.py']})
p=root/'manifest_v2.json'
if p.exists():raise ValueError('fresh manifest required')
p.write_text(json.dumps(m,indent=2));print(p)

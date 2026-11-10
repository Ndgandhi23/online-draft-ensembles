"""Freeze real original-user prompts; selection never examines cached responses."""
import hashlib,json,random
from pathlib import Path
from transformers import AutoTokenizer
root=Path(__file__).resolve().parents[2];cache=root.parent/'MoEficationSetUp/cache'
SPLITS={'gsm_train11','spider_train11'}
def items(value):
 out=set()
 if isinstance(value,list):
  if len(value)==2 and isinstance(value[0],str) and value[0] in SPLITS and type(value[1]) is int:out.add(tuple(value))
  else:
   for x in value:out|=items(x)
 elif isinstance(value,dict):
  if value.get('split') in SPLITS and type(value.get('index')) is int:out.add((value['split'],value['index']))
  for k,v in value.items():
   if isinstance(k,str) and ':' in k:
    split,_,index=k.partition(':')
    if split in SPLITS and index.isdigit():out.add((split,int(index)))
   out|=items(v)
 return out
consumed=set()
for p in root.rglob('*.json'):
 try:consumed|=items(json.loads(p.read_text()))
 except (ValueError,OSError):pass
fresh=root/'results/output_study/fresh_confirmation_v1/locked_plan.json'
replay=root/'verified_feedback/locked_prompts_s0.json'
live=root/'live_online_reserved_prompts.json'
excluded=set()
fresh_data=json.loads(fresh.read_text());replay_data=json.loads(replay.read_text());live_data=json.loads(live.read_text())
excluded|=items(fresh_data['by_seed']);excluded|=items(fresh_data['dev'])
excluded|=items(replay_data['prompts']);excluded|=items(replay_data['warmup_prompts']);excluded|=items(live_data['prompts'])
tok=AutoTokenizer.from_pretrained('/tmp/online-modern-pair/target',use_fast=False,local_files_only=True)
system="A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions."
selected={};seen=set()
for split in sorted(SPLITS):
 rows=[]
 with (cache/f'responses_{split}.jsonl').open() as f:
  for line in f:rows.append(json.loads(line)['prompt'])
 candidates=[]
 for index in range(len(rows)):
  if (split,index) in excluded:continue
  prompt=rows[index];prefix='<s>'+system+' USER: ';suffix=' ASSISTANT:'
  if not prompt.startswith(prefix) or not prompt.endswith(suffix):raise ValueError('unknown source wrapper')
  text=prompt[len(prefix):-len(suffix)]
  canonical=hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
  messages=[dict(role='user',content=text)]
  ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
  if 2<=len(ids)<=256:candidates.append(dict(split=split,index=index,user_content=text,
    raw_text_sha256=hashlib.sha256(text.encode()).hexdigest(),canonical_text_sha256=canonical,
    input_token_ids=ids,model_token_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),input_tokens=len(ids)))
 random.Random(20261110).shuffle(candidates);chosen=[]
 for row in candidates:
  if row['canonical_text_sha256'] in seen:continue
  chosen.append(row);seen.add(row['canonical_text_sha256'])
  if len(chosen)==32:break
 if len(chosen)!=32:raise ValueError('insufficient eligible consumed development prompts')
 selected[split]=chosen
math=selected['gsm_train11'];sql=selected['spider_train11'];prompts=math[:16]+sql+math[16:]
assert len({(r['split'],r['index']) for r in prompts})==64
arms=['frozen','lora_1e-4','lora_3e-4','full_1e-5','full_3e-5'];random.Random(20261110).shuffle(arms)
m=dict(status='LOCKED_BEFORE_OUTCOMES',selection_seed=20261110,schedule='math16-SQL32-math16',prompts=prompts,
 prompt_cap=256,response_cap=64,max_length=512,tree_reserve=69,no_truncation=True,
 source='Only originalusercontent extracted from01_cache documentedVicunawrapping; responsesignored',
 selection='Uniformfixedshuffle ofexistingcacheddevelopmentpromptpool minusfresh480/replay132/live32; modelpromptlengthcaponly; no cachedresponseconditions',
 exclusion_sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [fresh,replay,live]},
 template=dict(add_generation_prompt=True,enable_thinking=False),arms=arms,
 objective='OfficialguardedtokenTTT3/.8depth/fullBT;1update,Adam(.9,.95),clip.5',
 configs=dict(lora_r8=[1e-4,3e-4],full_draft=[1e-5,3e-5]),frozen_mappings=True,
 gate='Tunedfulldraft useful_tokens/verification_call >=3% vsbestLoRA ANDfrozen overalwithoutdroppingeitherdomain;development screenonly')
p=Path(__file__).with_name('locked_prompts.json')
if p.exists():raise ValueError('alreadylocked')
p.write_text(json.dumps(m,indent=2));print('LOCKED64',arms,'lengthrange',min(r['input_tokens'] for r in prompts),max(r['input_tokens'] for r in prompts))

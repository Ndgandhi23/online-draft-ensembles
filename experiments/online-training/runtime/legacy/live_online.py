"""Two-request true live trace/update smoke. No cached teacher traces are used.

Fp32 target/draft, official EAGLE1 source. Completed-request features are acquired
with an extra full teacher forward and charged. Scale requires a new manifest.
"""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,json,sys,time,random
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def live_batch(tokens,hidden,prompt_length):
    """h_j + x_(j+1) predicts h_(j+1); its LM label is x_(j+2)."""
    import torch
    L=tokens.shape[1]
    if hidden.shape[:2]!=tokens.shape or not 2<=prompt_length<L:
        raise ValueError('invalid completed sequence alignment')
    mask=torch.zeros((1,L-1),dtype=torch.bool,device=hidden.device)
    mask[:,max(prompt_length-2,0):L-2]=True
    return dict(nxt=tokens[:,1:].to(hidden.device),feats={'final':hidden[:,:-1]},
                tgt=hidden[:,1:],mask=mask)


def prepare(path,reserved=None):
    if path.exists():raise ValueError('fresh manifest required')
    system="A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. "
    prompts=[dict(id='smoke_math',domain='math',prompt=system+'USER: A shop sells notebooks for 3 dollars each. What is the cost of 7 notebooks? Show the calculation. ASSISTANT:'),
             dict(id='smoke_sql',domain='sql',prompt=system+'USER: Write a SQL query using table orders(customer_id, amount) to find the total amount for each customer. ASSISTANT:')]
    arms=['frozen','head']
    if reserved is not None:
        reserved_data=json.loads(reserved.read_text())
        math=[r for r in reserved_data['prompts'] if r['split']=='gsm_train11']
        sql=[r for r in reserved_data['prompts'] if r['split']=='spider_train11']
        if len(math)!=16 or len(sql)!=16:raise ValueError('need16math16SQL')
        prompts=[dict(id=r['split']+':'+str(r['index']),domain='math' if r['split']=='gsm_train11' else 'sql',
                      prompt_tokens=r['prompt_tokens'],prompt_sha256=r['prompt_sha256']) for r in math[:8]+sql+math[8:]]
        if len({r['prompt_sha256'] for r in prompts})!=32:raise ValueError('duplicate prompt hash')
        random.Random(20261110).shuffle(arms)
    sources=[Path(__file__),ROOT/'adapter_export.py',ROOT/'live_eval.py',ROOT/'rollout.py']
    m=dict(kind='two-request live feasibility only',prompts=prompts,tokens=64,seed=0,rank=8,lr=3e-4,
      checkpoint_sha256=digest(ROOT.parent/'MoEficationSetUp/cache/ckpt/e9_T1_12k.pt'),
      updates=1,horizon=3,arms=arms,dtype='float32 target/features/training/draft',
      source_sha256={p.name:digest(p) for p in sources},
      upstream_commit='4a9cf3a1f6cd4a294e6d30a4e7c77cba246d7ca5',
      teacher_feature_source='extra completed-sequence full forward, normalized last_hidden_state; charged adaptive only',
      mask='j in [max(P-2,0), L-2), LM target predicts actual response token ids[j+2]',
      validation='serial target reference separately timed; no reference labels enter training before serving',
      costs='method=serve+teacher collection+batch/transfer+update+deployment; diagnostic reference/parity recorded separately')
    if reserved is not None:
        m.update(kind='32-request live online pilot',reserved_prompt_file=str(reserved),reserved_sha256=digest(reserved),
                 schedule='math8-SQL16-math8',arm_order='seed20261110 randomized whole arms; order confounding remains',
                 boundary_checkpoints=[8,24,32],prompt_selection='Only prompt tokens/P<=256; prior online IDs excluded, no response conditions')
    path.write_text(json.dumps(m,indent=2))


def run(manifest,output,upstream):
    import torch
    import torch.nn.functional as F
    from adapter_export import export_state,LINEARS
    from live_eval import target_greedy,useful_tokens,synchronize_devices
    from rollout import unroll,objective
    if output.exists():raise ValueError('fresh output required')
    m=json.loads(manifest.read_text())
    for n,h in m['source_sha256'].items():
        if digest(ROOT/n)!=h:raise ValueError('source changed after freeze: '+n)
    sys.path[:0]=[str(upstream),str(ROOT.parent/'MoEficationSetUp/code')]
    from eagle.model.ea_model import EaModel
    from eagle.model.utils import reset_tree_mode
    import e3_views as e3
    from e11_lora import LoraHead
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(m['seed'])
    cache=ROOT.parent/'MoEficationSetUp/cache'
    mapping={'model.embed_tokens':0,'model.norm':1,'lm_head':0}
    mapping.update({'model.layers.'+str(i):0 if i<16 else 1 for i in range(32)})
    load_start=time.perf_counter()
    server=EaModel.from_pretrained(base_model_path=str(cache/'vicuna'),ea_model_path=str(cache/'eagle_head'),
        torch_dtype=torch.float32,device_map=mapping,local_files_only=True).eval()
    for p in server.base_model.parameters():p.requires_grad_(False)
    public=e3.load_sd();ck=torch.load(cache/'ckpt/e9_T1_12k.pt',map_location='cpu',weights_only=True)
    synchronize_devices();common_loading_seconds=time.perf_counter()-load_start
    adaptive_setup_start=time.perf_counter()
    head=e3.Head(public,1).to('cuda:1').float().eval();head.load_state_dict(ck,strict=False)
    lh=LoraHead(head,r=m['rank'],K=1,seed=m['seed']);lh.set_active(0)
    optimizer=torch.optim.AdamW(lh.params(0),lr=m['lr'],betas=(.9,.95),weight_decay=0)
    teacher_lm=server.base_model.lm_head.weight.detach().to('cuda:1').clone()
    synchronize_devices();adaptive_setup_seconds=time.perf_counter()-adaptive_setup_start
    validation_setup_start=time.perf_counter()
    teacher_reference=server.base_model.lm_head.weight.detach().clone()
    synchronize_devices();validation_setup_seconds=time.perf_counter()-validation_setup_start
    def base_state():
        result={n+'.weight':lh.lins[n].base.weight for n in LINEARS}
        result.update({'fc.bias':lh.lins['fc'].base.bias,'norm_w':lh.head.norm_w})
        return result
    def deploy(adapted):
        # GPU-resident explicit merge, followed by strict copy into independent draft.
        lora={n+'.'+ab:getattr(layer,ab)[0] for n,layer in lh.lins.items() for ab in 'AB'} if adapted else None
        with torch.no_grad():
            state=export_state(server.ea_layer.state_dict(),base_state(),lora)
            server.ea_layer.load_state_dict(state,strict=True);server.ea_layer.reset_kv()
    deploy(False);synchronize_devices();setup_seconds=time.perf_counter()-load_start
    result=dict(manifest=m,manifest_sha256=digest(manifest),setup_seconds=setup_seconds,
                target_immutable=True,output_equivalence=True,arms=[],feasibility_only=True,
                common_loading_seconds=common_loading_seconds,adaptive_setup_seconds=adaptive_setup_seconds,
                validation_setup_seconds=validation_setup_seconds)
    def save():output.write_text(json.dumps(result,indent=2))
    # One excluded warmup per path, on first smoke prompt; record setup overhead.
    def encode(prompt):
        return torch.tensor([prompt['prompt_tokens']],device='cuda:0') if 'prompt_tokens' in prompt else server.tokenizer(prompt['prompt'],return_tensors='pt').input_ids.to('cuda:0')
    ids=encode(m['prompts'][0])
    warm=time.perf_counter();server.eagenerate(ids,max_new_tokens=m['tokens']-1);target_greedy(server,ids,m['tokens']);synchronize_devices()
    result['warmup_seconds']=time.perf_counter()-warm
    for arm in m['arms']:
      synchronize_devices();arm_setup_start=time.perf_counter();deploy(False);synchronize_devices()
      initial_deployment_seconds=time.perf_counter()-arm_setup_start;rows=[]
      for index,prompt in enumerate(m['prompts']):
        allstart=time.perf_counter();ids=encode(prompt);synchronize_devices();input_preparation_seconds=time.perf_counter()-allstart
        synchronize_devices();start=time.perf_counter();generated=server.eagenerate(ids,max_new_tokens=m['tokens']-1);synchronize_devices()
        serving_seconds=time.perf_counter()-start
        generated_ids=useful_tokens(generated,ids.shape[1],m['tokens'],server.tokenizer.eos_token_id)
        # Correctness instrumentation, distinct from method cost; never training data.
        start=time.perf_counter();reference=target_greedy(server,ids,m['tokens']);synchronize_devices()
        reference_seconds=time.perf_counter()-start
        truth=useful_tokens(reference,ids.shape[1],m['tokens'],server.tokenizer.eos_token_id)
        if generated_ids!=truth:
            result['output_equivalence']=False
            result['failure']=dict(arm=arm,index=index,generated=generated_ids,reference=truth);save()
            raise AssertionError('greedy output mismatch')
        row=dict(request=index,prompt_id=prompt['id'],served_version=index if arm=='head' else 0,
            useful_tokens=len(generated_ids),actual_generated_tokens=generated.shape[1]-ids.shape[1],token_ids=generated_ids,
            serving_seconds=serving_seconds,input_preparation_seconds=input_preparation_seconds,diagnostic_reference_seconds=reference_seconds,
            label_collection_seconds=0.,batch_transfer_seconds=0.,update_seconds=0.,deployment_seconds=0.,parity_seconds=0.)
        if arm=='head':
          start=time.perf_counter()
          completed=torch.cat([ids,torch.tensor([generated_ids],device='cuda:0')],-1)
          reset_tree_mode(server)
          with torch.no_grad():
            hidden=server.base_model.model(input_ids=completed,use_cache=False,output_hidden_states=False).last_hidden_state.detach()
          synchronize_devices();row['label_collection_seconds']=time.perf_counter()-start
          start=time.perf_counter();bt=live_batch(completed,hidden,ids.shape[1]);synchronize_devices()
          row['batch_transfer_seconds']=time.perf_counter()-start
          start=time.perf_counter()
          with torch.no_grad():
            labels=F.linear(bt['tgt'][bt['mask']],teacher_lm).argmax(-1)
            positions=bt['mask'][0].nonzero().flatten()
            actual=completed[0,positions.to('cuda:0')+2].to(labels.device)
            if not torch.equal(labels,actual):
                result['passed']=False
                result['failure']=dict(type='label_alignment',arm=arm,request=index,prompt_id=prompt['id'],
                    response_positions=positions.tolist(),teacher_labels=labels.tolist(),actual_tokens=actual.tolist(),row=row)
                save();raise AssertionError('full-prefill label alignment/numerical mismatch')
            # Validate live batch against official architecture before learning.
            pred=lh.head(bt['nxt'],[bt['feats']['final']])
            server.ea_layer.tree_mask=None
            official=server.ea_layer(bt['feats']['final'],bt['nxt'],use_cache=False)
            try:torch.testing.assert_close(pred,official,rtol=2e-4,atol=2e-4)
            except AssertionError:
                result['passed']=False
                result['failure']=dict(type='export_parity',arm=arm,request=index,prompt_id=prompt['id'],
                    max_abs=float((pred-official).abs().max()),row=row)
                save();raise
          synchronize_devices();row['parity_seconds']=time.perf_counter()-start
          row.update(prompt_tokens=ids.shape[1],sequence_tokens=completed.shape[1],response_loss_positions=int(bt['mask'].sum()),
                     target_feature_dtype=str(hidden.dtype),label_alignment_exact=True,preupdate_export_parity=True)
          synchronize_devices();start=time.perf_counter();optimizer.zero_grad(set_to_none=True)
          outputs=unroll(lh.head,bt,m['horizon'],noise=False)
          loss,_=objective(outputs,bt['tgt'],teacher_lm,bt['mask'],mode='uniform')
          loss.backward();gn=torch.nn.utils.clip_grad_norm_(lh.params(0),.5)
          if not torch.isfinite(gn):raise FloatingPointError('nonfinite gradient')
          optimizer.step();synchronize_devices();row['update_seconds']=time.perf_counter()-start
          row.update(loss=float(loss.detach()),gradient_norm=float(gn),completed_optimizer_updates=index+1)
          start=time.perf_counter();deploy(True);synchronize_devices();row['deployment_seconds']=time.perf_counter()-start
          del outputs,loss,pred,official,hidden,bt,completed
        if arm=='head' and index+1 in m.get('boundary_checkpoints',[]):
            checkpoint_start=time.perf_counter()
            checkpoint_path=output.with_name(output.stem+f'_boundary{index+1}.pt')
            torch.save(dict(requests_completed=index+1,lora=lh.get_state(0),optimizer=optimizer.state_dict()),checkpoint_path)
            synchronize_devices();row['boundary_checkpoint_seconds']=time.perf_counter()-checkpoint_start
            row['boundary_checkpoint']=str(checkpoint_path)
        row['method_seconds']=row.get('boundary_checkpoint_seconds',0)+sum(row[k] for k in ['input_preparation_seconds','serving_seconds','label_collection_seconds','batch_transfer_seconds','update_seconds','deployment_seconds'])
        row['fully_instrumented_seconds']=time.perf_counter()-allstart
        rows.append(row)
        if not torch.equal(server.base_model.lm_head.weight,teacher_reference):raise AssertionError('teacher LM changed')
        result['arms']=[r for r in result['arms'] if r['arm']!=arm]+[dict(arm=arm,initial_deployment_seconds=initial_deployment_seconds,rows=rows)]
        save();print('REQUEST_DONE',arm,index,'tokens',len(generated_ids),flush=True)
    result['passed']=True
    for arm in result['arms']:
        arm['useful_tokens']=sum(r['useful_tokens'] for r in arm['rows'])
        arm['primary_method_seconds']=sum(r['method_seconds'] for r in arm['rows'])+arm['initial_deployment_seconds']+(adaptive_setup_seconds if arm['arm']=='head' else 0)
        arm['primary_tokens_per_second']=arm['useful_tokens']/arm['primary_method_seconds']
        arm['serving_seconds']=sum(r['serving_seconds'] for r in arm['rows'])
        arm['serving_tokens_per_second']=arm['useful_tokens']/arm['serving_seconds']
    save()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--prepare',action='store_true');p.add_argument('--reserved-prompts',type=Path);p.add_argument('--output',type=Path);p.add_argument('--upstream',type=Path);a=p.parse_args()
    if a.prepare:prepare(a.manifest,a.reserved_prompts)
    else:run(a.manifest,a.output,a.upstream)


if __name__=='__main__':main()

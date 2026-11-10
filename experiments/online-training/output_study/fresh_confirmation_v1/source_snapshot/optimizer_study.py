"""Prequential optimizer-state factorial on cached train/dev sequences; see PREREG."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time


def schedule_multiplier(local_step, steps_per_request, warmup):
    if steps_per_request < 1 or not 0 <= local_step < steps_per_request:
        raise ValueError('invalid local update index')
    return (local_step + 1) / steps_per_request if warmup else 1.0


def stream_domains(kind, requests):
    if requests < 3:
        raise ValueError('at least three requests required')
    if kind == 'stationary':
        return ['math'] * requests
    if kind == 'return':
        n = requests // 3
        return ['math'] * n + ['code'] * n + ['math'] * (requests-2*n)
    if kind == 'alternating':
        return ['math' if i % 2 == 0 else 'code' for i in range(requests)]
    raise ValueError('unknown stream')


def make_stream(kind, requests, pools):
    counts = dict(math=0, code=0)
    result = []
    for domain in stream_domains(kind, requests):
        if counts[domain] >= len(pools[domain]):
            raise ValueError('insufficient unique training requests')
        result.append(pools[domain][counts[domain]])
        counts[domain] += 1
    return result


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fresh_optimizer(parameters, lr):
    import torch
    return torch.optim.AdamW(parameters, lr=lr, betas=(.9,.95), weight_decay=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--requests', type=int, default=30)
    ap.add_argument('--updates', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-length', type=int, default=512)
    ap.add_argument('--starts', type=int, default=16)
    ap.add_argument('--dev-every', type=int, default=10)
    ap.add_argument('--lrs', default='1e-4,3e-4')
    ap.add_argument('--streams', default='stationary,return,alternating')
    a = ap.parse_args()
    if min(a.requests, a.updates, a.starts, a.dev_every) < 1 or a.output_dir.exists():
        raise ValueError('positive settings and fresh output directory required')
    import torch
    from rollout import unroll, objective
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'MoEficationSetUp/code'))
    import e3_views as e3
    import e6_sim as sim
    from e11_lora import LoraHead, load_trunk
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no downloads')
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    a.output_dir.mkdir(parents=True)
    started = time.perf_counter()
    train_splits = dict(math='gsm_train11', code='code_train11')
    dev_splits = dict(math='math_dev11', code='code_dev11')

    def prompt_hash(item):
        m = e3.split(item[0]).meta
        idx = item[1]
        off, lo = int(m['off'][idx]), int(m['lo'][idx])
        return hashlib.sha256(m['tok'][off:off+lo+1].long().numpy().tobytes()).hexdigest()

    def candidates(split):
        m = e3.split(split).meta
        return [(split,i) for i in range(len(m['len'])) if bool(m['exact'][i]) and 8 < int(m['len'][i]) <= a.max_length and int(m['lo'][i]) < int(m['len'][i])-7 and int(m['hi'][i]) > int(m['lo'][i])]
    dev = {domain:candidates(split)[:2] for domain,split in dev_splits.items()}
    if any(len(items) < 2 for items in dev.values()):
        raise ValueError('insufficient dev cache')
    dev_hashes = {prompt_hash(item) for items in dev.values() for item in items}
    pools = {}
    for domain, split in train_splits.items():
        pools[domain] = [item for item in candidates(split) if prompt_hash(item) not in dev_hashes]
        random.Random(a.seed).shuffle(pools[domain])
    streams = {kind:make_stream(kind,a.requests,pools) for kind in a.streams.split(',')}
    used_items = sorted({item for items in streams.values() for item in items})
    ckpt = Path(e3.CACHE)/'ckpt/e9_T1_12k.pt'
    manifest = dict(config=vars(a)|{'output_dir':str(a.output_dir)}, command=[sys.executable]+sys.argv,
                    device=torch.cuda.get_device_name(),torch_version=torch.__version__,checkpoint=str(ckpt),checkpoint_sha256=digest_file(ckpt),
                    sources={str(Path(__file__).resolve()):digest_file(__file__), 'rollout.py':digest_file(Path(__file__).with_name('rollout.py'))},
                    streams=streams, dev=dev, train_prompt_hashes={f'{n}:{i}':prompt_hash((n,i)) for n,i in used_items},
                    dev_prompt_hashes={f'{n}:{i}':prompt_hash((n,i)) for items in dev.values() for n,i in items},
                    protocol='Prequential stream chain tau before updating; full current-request uniform TTT U3, rank8 LoRA, no replay or boundary oracle. Full contexts preserved.',
                    timing_scope='row total includes scoring+batching+updates; update_seconds includes forward/backward/clip/Adam, excludes batching and scoring; startup tracked separately. FLOPs dense matmul estimate excludes attention and optimizer.')
    (a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
    lm = torch.load(Path(e3.CACHE)/'lm_head.pt',map_location='cuda',weights_only=True).float()
    lh = LoraHead(load_trunk('T1k12'),r=8,K=1,seed=a.seed)
    lh.set_active(0)
    initial = lh.get_state(0)
    pbase, plora = lh.n_base_params(),lh.n_lora_params()

    @torch.no_grad()
    def score_unmerged(item):
        # Exact greedy simulator math in float32; bounded deterministic starts.
        m=e3.split(item[0]).meta
        data=sim.seq_data(m,e3.split(item[0]).layer('final'),item[1])
        if data is None:
            raise ValueError('no eligible chain starts')
        f,tk,js,teach=data
        if len(js)>a.starts:
            select=torch.linspace(0,len(js)-1,a.starts,device='cuda').long()
            js,teach=js[select],teach[select]
        pref=sim.prefix(lh.head,f[:-1],tk[1:])
        ids=sim.run_chain(lh.head,lm,pref,js,teach)
        hits=ids[:,:,0]==teach
        tau=1+hits.long().cumprod(1).sum(1)
        return dict(chain_tau=float(tau.float().mean()),start_count=len(js),start_positions=js.tolist(),depth1_accuracy=float(hits[:,0].float().mean()),context_tokens=len(tk)-1)

    @torch.no_grad()
    def score(item):
        # Follow E11 simulator lifecycle; restore active adapter for training.
        lh.set_active(-1)
        lh.merge(0)
        try:
            return score_unmerged(item)
        finally:
            lh.unmerge()
            lh.set_active(0)

    def dev_score():
        return {domain:[dict(item=item,**score(item)) for item in items] for domain,items in dev.items()}

    lh.head.eval()
    # B=0 adapter must exactly match the frozen trunk on the fixed first request.
    lh.set_active(-1)
    base_check=score_unmerged(used_items[0])
    lh.set_active(0)
    adapter_check=score(used_items[0])
    if base_check != adapter_check or base_check['start_count'] <= 0:
        raise AssertionError('initial adapter differs from frozen trunk')
    manifest['initial_frozen_adapter_exact_match'] = True
    manifest['initial_check_item'] = used_items[0]
    manifest['initial_check_score'] = base_check
    (a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
    frozen_start=time.perf_counter()
    frozen={f'{n}:{i}':score((n,i)) for n,i in used_items}
    initial_dev=dev_score()
    frozen_seconds=time.perf_counter()-frozen_start
    (a.output_dir/'frozen.json').write_text(json.dumps(dict(scores=frozen,dev=initial_dev,seconds=frozen_seconds),indent=2))
    startup_seconds=time.perf_counter()-started
    print('FROZEN_DONE',len(frozen),'seconds',frozen_seconds,flush=True)
    for kind,stream in streams.items():
        for lr in map(float,a.lrs.split(',')):
            for reset in (False,True):
                for warmup in (False,True):
                    label=f'{kind}_lr{lr:g}_{"reset" if reset else "persistent"}_{"warmup" if warmup else "constant"}'
                    lh.load_state(0,initial)
                    opt=fresh_optimizer(lh.params(0),lr)
                    rows=[]
                    history=[]
                    output=a.output_dir/f'{label}.json'
                    jsonl=a.output_dir/f'{label}.jsonl'
                    arm_start=time.perf_counter()
                    for t,item in enumerate(stream):
                        torch.cuda.synchronize()
                        row_start=time.perf_counter()
                        lh.head.eval()
                        score_start=time.perf_counter()
                        served=score(item)
                        devnow=dev_score() if t%a.dev_every==0 else None
                        torch.cuda.synchronize()
                        score_seconds=time.perf_counter()-score_start
                        # No optimizer/model change until current-request score completed.
                        if reset:
                            opt=fresh_optimizer(lh.params(0),lr)
                        lh.head.train()
                        bt=e3.make_batch([item],['final'],{'final':1.0})
                        context=bt['nxt'].numel()
                        responses=int(bt['mask'].sum())
                        update_seconds=0.;losses=[];norms=[]
                        for update in range(a.updates):
                            for group in opt.param_groups:
                                group['lr']=lr*schedule_multiplier(update,a.updates,warmup)
                            opt.zero_grad(set_to_none=True)
                            torch.cuda.synchronize()
                            update_start=time.perf_counter()
                            with torch.autocast('cuda',dtype=torch.bfloat16):
                                outs=unroll(lh.head,bt,3,noise=False)
                                loss,_=objective(outs,bt['tgt'],lm,bt['mask'],mode='uniform')
                            loss.backward()
                            norm=torch.nn.utils.clip_grad_norm_(lh.params(0),.5)
                            if not torch.isfinite(norm):
                                raise FloatingPointError('nonfinite gradient')
                            opt.step()
                            torch.cuda.synchronize()
                            update_seconds+=time.perf_counter()-update_start
                            losses.append(float(loss.detach()));norms.append(float(norm))
                        steps=[int(state['step']) for state in opt.state.values()]
                        row=dict(request=t,item=item,domain='math' if item[0]==train_splits['math'] else 'code',preupdate=served,frozen=frozen[f'{item[0]}:{item[1]}'],dev=devnow,
                                 update_losses=losses,gradient_norms=norms,optimizer_state_step_min=min(steps),optimizer_state_step_max=max(steps),
                                 optimizer_updates=a.updates,context_tokens=context,response_tokens=responses,recursive_context_tokens=context*3*a.updates,
                                 estimated_train_matmul_flops=a.updates*(3*(4*pbase+6*plora)*context+(2+4*3)*lm.numel()*context),
                                 update_seconds=update_seconds,scoring_seconds=score_seconds,total_seconds=time.perf_counter()-row_start)
                        rows.append(row)
                        with jsonl.open('a') as out:
                            out.write(json.dumps(row)+'\n')
                        if (t+1)%10==0:
                            gain=sum(r['preupdate']['chain_tau']-r['frozen']['chain_tau'] for r in rows)/len(rows)
                            print(label,t+1,'tau_gain',round(gain,5),'sec',round(time.perf_counter()-arm_start,2),flush=True)
                        del outs,loss,bt
                    lh.head.eval()
                    final_dev=dev_score()
                    result=dict(label=label,stream=kind,seed=a.seed,lr=lr,reset_each_request=reset,request_local_warmup=warmup,updates_per_request=a.updates,rows=rows,initial_dev=initial_dev,final_dev=final_dev,arm_seconds=time.perf_counter()-arm_start,startup_seconds=startup_seconds,
                                mean_prequential_tau=sum(r['preupdate']['chain_tau'] for r in rows)/len(rows),mean_frozen_tau=sum(r['frozen']['chain_tau'] for r in rows)/len(rows),
                                caveats=['Cached exact greedy teacher trajectories; no live target generation or sealed test.', 'Bounded-start actual chain tau; no full-tree tau or serving-speed estimate.','Exploratory small development panels; one seed does not establish significance.'])
                    output.write_text(json.dumps(result,indent=2))
                    print('ARM_DONE',label,'gain',result['mean_prequential_tau']-result['mean_frozen_tau'],flush=True)
                    del opt
                    gc.collect();torch.cuda.empty_cache()
    print('ALL_DONE',time.perf_counter()-started,flush=True)


if __name__=='__main__':
    main()

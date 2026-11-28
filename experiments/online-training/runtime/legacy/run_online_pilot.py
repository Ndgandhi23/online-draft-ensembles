"""Bounded cached causal replay + recursive-feature TTT integration diagnostic.

No live generation, sealed tests, downloads, or throughput claim. Full contexts
are preserved; only explicitly selected response losses receive direct weight.
"""
import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import random
import sys
import time
from replay import ReplaySampler


def group_draws(draws, registry, before_step):
    groups = defaultdict(list)
    for token in draws:
        if token.step >= before_step:
            raise ValueError('noncausal replay reference')
        item, positions = registry[token.record]
        if token.offset < 0 or token.offset >= len(positions):
            raise ValueError('reference outside response mask')
        groups[item].append(positions[token.offset])
    return dict(groups)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--segment', type=int, default=3)
    ap.add_argument('--budget', type=int, default=16)
    ap.add_argument('--horizon', type=int, default=2)
    ap.add_argument('--max-length', type=int, default=256)
    ap.add_argument('--seed', type=int, default=19)
    a = ap.parse_args()
    if a.output.exists() or min(a.segment, a.budget, a.horizon) < 1:
        raise ValueError('fresh output and positive sizes required')
    import torch
    import torch.nn.functional as F
    from rollout import unroll, objective
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'MoEficationSetUp/code'))
    import e3_views as e3
    from e11_lora import LoraHead, load_trunk
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no fallback or downloads')
    train_names = ['gsm_train11', 'code_train11']
    dev_names = ['math_dev11', 'code_dev11']
    def candidates(split):
        m = e3.split(split).meta
        return [(split, i) for i in range(len(m['len'])) if bool(m['exact'][i]) and
                1 < int(m['len'][i]) <= a.max_length and int(m['hi'][i]) > int(m['lo'][i])]
    pools = [candidates(s) for s in train_names]
    if len(pools[0]) < 2*a.segment or len(pools[1]) < a.segment:
        raise RuntimeError('not enough exact short cached train records')
    stream = pools[0][:a.segment] + pools[1][:a.segment] + pools[0][a.segment:2*a.segment]
    dev = [candidates(s)[0] for s in dev_names]
    assert not set(stream) & set(dev)
    lm = torch.load(Path(e3.CACHE) / 'lm_head.pt', map_location='cuda', weights_only=True)
    def batch(item):
        return e3.make_batch([item], ['final'], {'final': 1.0})
    def response_positions(item):
        m = e3.split(item[0]).meta
        return list(range(int(m['lo'][item[1]]), min(int(m['hi'][item[1]]), int(m['len'][item[1]])-1)))
    def selected_objective(model, bt, positions):
        outputs = unroll(model, bt, a.horizon, noise=False)
        idx = torch.tensor(positions, device='cuda')
        selected = [o[:, idx] for o in outputs]
        target = bt['tgt'][:, idx]
        mask = torch.ones((1, len(positions)), device='cuda', dtype=torch.bool)
        loss, info = objective(selected, target, lm, mask, mode='uniform')
        return loss, selected[-1], target
    @torch.no_grad()
    def score(model, item):
        bt = batch(item)
        positions = response_positions(item)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, out, target = selected_objective(model, bt, positions)
            pred = F.linear(out.to(lm.dtype), lm).argmax(-1)
            truth = F.linear(target.to(lm.dtype), lm).argmax(-1)
        return dict(item=item, response_tokens=len(positions), loss=float(loss),
                    teacher_greedy_top1=float((pred == truth).float().mean()))
    frozen_head = load_trunk('T1k12')
    frozen = dict(dev=[score(frozen_head, item) for item in dev],
                  stream=[score(frozen_head, item) for item in stream])
    del frozen_head
    gc.collect()
    torch.cuda.empty_cache()
    all_results = []
    for policy, scale in [('current_only_matched_tokens', None), ('uniform_mixture', None), ('age_mixture', 1.5)]:
        torch.manual_seed(a.seed)
        lh = LoraHead(load_trunk('T1k12'), r=8, K=1, seed=a.seed)
        lh.set_active(0)
        lh.head.eval()
        opt = torch.optim.AdamW(lh.params(0), lr=1e-4, betas=(0.9,0.95), weight_decay=0)
        sampler = ReplaySampler(64, 256, age_scale=scale, seed=a.seed)
        registry = {}
        rows = []
        initial = [score(lh.head, item) for item in dev]
        for step, item in enumerate(stream):
            torch.cuda.synchronize()
            start = time.perf_counter()
            # Both stream and held-out domain scores precede replay and update.
            served = score(lh.head, item)
            domain = 0 if item[0] == train_names[0] else 1
            heldout = score(lh.head, dev[domain])
            draws, stats = sampler.sample(a.budget, step)
            if policy == 'current_only_matched_tokens':
                draws = []
                stats = dict(stats, sampled_tokens=0, unique_tokens=0, duplicate_tokens=0, effective_sample_count=0,
                             shortfall=0, recent_draws=0, reservoir_draws=0, requested_tokens=0)
            groups = group_draws(draws, registry, step)
            positions = response_positions(item)
            ncurrent = a.budget * (2 if step and policy == 'current_only_matched_tokens' else 1)
            current = random.Random(a.seed + step).choices(positions, k=ncurrent)
            groups.setdefault(item, []).extend(current)
            total = ncurrent + len(draws)
            opt.zero_grad(set_to_none=True)
            padded = 0
            train_loss = 0.0
            torch.cuda.synchronize()
            update_start = time.perf_counter()
            for source, selected in groups.items():
                bt = batch(source)  # Entire original causal context; never truncated.
                assert all(bool(bt['mask'][0, p]) for p in selected)
                padded += bt['nxt'].numel()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, _, _ = selected_objective(lh.head, bt, selected)
                    scaled = loss * len(selected) / total
                scaled.backward()
                train_loss += float(scaled.detach())
                del loss, scaled, bt
            gn = torch.nn.utils.clip_grad_norm_(lh.params(0), 0.5)
            if not torch.isfinite(gn): raise FloatingPointError('nonfinite gradient')
            opt.step()
            torch.cuda.synchronize()
            update_seconds = time.perf_counter() - update_start
            rid = f'{step}:{item[0]}:{item[1]}'
            registry[rid] = (item, positions)
            sampler.ingest(rid, len(positions), step)
            rows.append(dict(step=step, item=item, preupdate_stream=served, preupdate_dev=heldout,
                             replay=stats, current_loss_tokens=ncurrent, total_loss_tokens=total,
                             train_context_tokens=padded, recursive_context_tokens=padded*a.horizon,
                             source_sequences=len(groups), train_loss=train_loss,
                             grad_norm=float(gn), update_seconds=update_seconds,
                             total_seconds=time.perf_counter()-start))
            print(policy, step, 'dev', heldout['loss'], 'top1', heldout['teacher_greedy_top1'], 'train', train_loss, flush=True)
        final = [score(lh.head, item) for item in dev]
        all_results.append(dict(policy=policy, replay_config=sampler.config, initial_dev=initial,
                                final_dev=final, rows=rows, optimizer_steps=len(rows)))
        del lh, opt
        gc.collect()
        torch.cuda.empty_cache()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as handle:
        json.dump(dict(config=vars(a)|{'output':str(a.output)}, device=torch.cuda.get_device_name(),
                       checkpoint='T1k12/e9_T1_12k.pt', train_stream=stream, dev_items=dev,
                       frozen=frozen, results=all_results, caveats=['Single seed bounded integration diagnostic.',
                        'Cached frozen teacher anchors; current draft features regenerated every update.',
                        'Teacher-forced tokens and parallel recursive-feature TTT; not live speculative generation.',
                        'Equal selected loss-token budgets and steps; context tokens, FLOPs and wall time differ.',
                        'Dev diagnostics only; no sealed test, tau, throughput, or speedup measurement.']), handle, indent=2)


if __name__ == '__main__': main()

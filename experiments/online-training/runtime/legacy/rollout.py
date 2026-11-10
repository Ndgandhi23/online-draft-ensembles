"""Single-draft recursive-feature TTT with detached, bounded reach-proxy weights.

This is an accepted-path training surrogate, not an on-policy token rollout.
Tokens remain teacher forced; attention context is the E7 parallel approximation.
The soft proxy is draft probability of the teacher-greedy label, NOT the exact
stochastic speculative acceptance probability min(1,p/q). No speed claim follows.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F


def unroll(model, batch, horizon, noise=False):
    if horizon < 1:
        raise ValueError('horizon must be positive')
    initial = batch['feats']['final']
    out = model(batch['nxt'], [initial], noise=noise)
    outputs = [out]
    for _ in range(1, horizon):
        out = model(batch['nxt'], [torch.cat((initial[:, :1], out[:, :-1]), dim=1)])
        outputs.append(out)
    return outputs


@torch.no_grad()
def reach_weights(probabilities, valid, mixture=0.25, floor=0.05):
    """[depth,batch,time] label probabilities -> detached [mixture,1] weights.

    Reach at (k,j) multiplies predecessor proxies (k-1,j-1), recursively.
    The current prediction cannot downweight its own loss. These are RAW weights;
    objective() subsequently normalizes over the full response mask per depth.
    """
    if not 0 <= mixture <= 1 or not 0 <= floor <= 1:
        raise ValueError('mixture and floor must be in [0,1]')
    if probabilities.ndim != 3 or valid.shape != probabilities.shape[1:]:
        raise ValueError('expected probabilities [K,B,T] and valid [B,T]')
    if not torch.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError('probabilities must be finite and in [0,1]')
    reach = torch.ones_like(probabilities)
    for k in range(1, len(probabilities)):
        reach[k].fill_(1)  # j=0 resets to the true teacher feature at every depth
        reach[k, :, 1:] = reach[k-1, :, :-1] * probabilities[k-1, :, :-1] * valid[:, :-1]
    return mixture + (1-mixture) * reach.clamp(min=floor, max=1)


def objective(outputs, target, lm, mask, valid=None, mode='uniform', mixture=0.25, floor=0.05):
    """Mean over response positions, SUM over depth, matching E7 loss scaling.

    Mixed reach weights are normalized to response mean one per depth. For
    mixture>0 they are bounded by [mixture, 1/mixture]; floor strengthens this.
    mixture=floor=0 is permitted only when the masked reach mean is positive.

    Feature and soft-target CE terms retain gradients through recursive inputs.
    The common response mask matches E7 including its anchored initial positions.
    """
    if mode not in ('uniform', 'reach'):
        raise ValueError('unknown mode')
    if not mask.any():
        raise ValueError('empty response mask')
    valid = torch.ones_like(mask) if valid is None else valid
    if (mask & ~valid).any():
        raise ValueError('response mask includes padding')
    with torch.no_grad():
        teacher_logits = F.linear(target.to(lm.dtype), lm).float()
        teacher_prob = teacher_logits.softmax(-1)
        labels = teacher_logits.argmax(-1)
    logits = [F.linear(out.to(lm.dtype), lm).float() for out in outputs]
    proxies = torch.stack([x.detach().softmax(-1).gather(-1, labels[..., None]).squeeze(-1) for x in logits])
    weights = reach_weights(proxies, valid, mixture, floor) if mode == 'reach' else torch.ones_like(proxies)
    # Match uniform loss scale per depth. This runner uses one full sequence per
    # optimizer step; callers accumulating microbatches must normalize globally.
    if mode == 'reach':
        normalizer = weights[:, mask].mean(-1)[:, None, None]
        if (normalizer <= 0).any():
            raise ValueError('zero reach mean: use a positive mixture or floor')
        weights = weights / normalizer
    losses = []
    for out, logit in zip(outputs, logits):
        feature = F.smooth_l1_loss(out.float(), target.float(), reduction='none').mean(-1)
        soft = -(teacher_prob * logit.log_softmax(-1)).sum(-1)
        losses.append(feature + 0.1 * soft)
    per_position = torch.stack(losses)
    loss = (per_position * weights)[:, mask].sum() / mask.sum()
    if not torch.isfinite(loss):
        raise FloatingPointError('non-finite rollout loss')
    return loss, {'weights': weights, 'proxy': proxies, 'per_position': per_position.detach()}


def estimated_flops(model_parameters, lm_parameters, padded_tokens, response_tokens, horizon):
    """Dense matmul estimate, full-head training: 3x forward + LM teacher/pred/backward.

    Excludes attention, elementwise ops, optimizer and softmax; not measured FLOPs.
    LM implementation here projects all padded positions, so count those too.
    """
    return horizon * 6 * padded_tokens * model_parameters + (2 + 4*horizon) * padded_tokens * lm_parameters


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--steps', type=int, default=1)
    ap.add_argument('--horizon', type=int, choices=(1, 2, 4), required=True)
    ap.add_argument('--mode', choices=('uniform', 'reach'), required=True)
    ap.add_argument('--split', default='sharegpt_train')
    ap.add_argument('--max-length', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dev-prompts', type=int, default=4, help='Fixed sharegpt_val prompts, diagnostic only')
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    if a.split not in ('sharegpt_train', 'sharegpt_more_0', 'sharegpt_more_1', 'sharegpt_more_2', 'sharegpt_more_3'):
        raise ValueError('pilot training is restricted to explicit ShareGPT training splits')
    if a.steps < 1 or a.output.exists():
        raise ValueError('positive steps and fresh output required')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'MoEficationSetUp' / 'code'))
    import e3_views as e3
    if not torch.cuda.is_available():
        raise RuntimeError('cached EAGLE pilot requires CUDA; no downloads are attempted')
    torch.manual_seed(a.seed)
    model = e3.Head(e3.load_sd(), 1).cuda()
    for p in model.parameters():
        p.requires_grad_(True)
    lm = torch.load(Path(e3.CACHE) / 'lm_head.pt', map_location='cuda', weights_only=True)
    meta = e3.split(a.split).meta
    items = [(a.split, i) for i in range(len(meta['len'])) if bool(meta['exact'][i]) and 1 < int(meta['len'][i]) <= a.max_length and int(meta['hi'][i]) > int(meta['lo'][i])]
    if not items:
        raise RuntimeError('no cached exact sequences within length bound')
    # Identical deterministic item order and initialization for every arm/horizon.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0)
    @torch.no_grad()
    def dev_diagnostic():
        model.eval()
        devmeta = e3.split('sharegpt_val').meta
        devitems = [('sharegpt_val', i) for i in range(len(devmeta['len'])) if bool(devmeta['exact'][i]) and 1 < int(devmeta['len'][i]) <= a.max_length and int(devmeta['hi'][i]) > int(devmeta['lo'][i])][:a.dev_prompts]
        result = []
        for item in devitems:
            bt = e3.make_batch([item], ['final'], {'final': 1.0})
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs = unroll(model, bt, 4, noise=False)
                loss, info = objective(outputs, bt['tgt'], lm, bt['mask'])
                labels = F.linear(bt['tgt'].to(lm.dtype), lm).float().argmax(-1)
                accuracies = [float((F.linear(out.to(lm.dtype), lm).argmax(-1)[bt['mask']] == labels[bt['mask']]).float().mean()) for out in outputs]
            result.append(dict(item=item, response_tokens=int(bt['mask'].sum()), uniform_loss_by_depth=info['per_position'][:, bt['mask']].mean(-1).tolist(), greedy_top1_accuracy_by_depth=accuracies))
        model.train()
        return result
    pilot_start = time.perf_counter()
    before = dev_diagnostic()
    records = []
    for step in range(a.steps):
        item = items[step % len(items)]
        batch = e3.make_batch([item], ['final'], {'final': 1.0})
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs = unroll(model, batch, a.horizon, noise=False)
            loss, info = objective(outputs, batch['tgt'], lm, batch['mask'], mode=a.mode)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        if not torch.isfinite(gn):
            raise FloatingPointError('non-finite gradient')
        optimizer.step()
        torch.cuda.synchronize()
        records.append(dict(step=step+1, item=item, loss=float(loss.detach()), gradient_norm=float(gn), weight_min=float(info['weights'][:, batch['mask']].min()), weight_max=float(info['weights'][:, batch['mask']].max()), seconds=time.perf_counter()-start, estimated_matmul_flops=estimated_flops(sum(p.numel() for p in model.parameters()), lm.numel(), batch['nxt'].numel(), int(batch['mask'].sum()), a.horizon)))
    after = dev_diagnostic()
    pilot_seconds = time.perf_counter() - pilot_start
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as out:
        json.dump(dict(config=vars(a) | {'output': str(a.output)}, records=records, dev_before=before, dev_after=after, pilot_seconds_including_dev=pilot_seconds, timing_scope='Per-step seconds cover synchronized forward, loss, backward, clipping and optimizer; exclude batching, zero_grad and dev. pilot_seconds includes dev and batches, excludes model/cache loading.', gpu=torch.cuda.get_device_name(), caveat='Bounded training pilot; fixed short development prompts are diagnostic only, no tau or speed measurement or heldout performance proof. Soft greedy-label reach proxy; teacher-forced tokens and approximate parallel attention.'), out, indent=2)


if __name__ == '__main__':
    main()

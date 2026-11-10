"""Metadata-only replay smoke pilot; no model, weights, or remote access."""
import argparse
import json
from pathlib import Path
from replay import ReplaySampler


def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='experiments/online-training/replay_pilot.json')
    args = parser.parse_args()
    cache = Path(__file__).resolve().parents[1] / 'MoEficationSetUp/cache/views'
    splits = ['gsm_train11', 'code_train11']
    metadata = {s: torch.load(cache / (s + '_meta.pt'), map_location='cpu', weights_only=True) for s in splits}
    stream = [(splits[0], i) for i in range(8)] + [(splits[1], i) for i in range(8)] + [(splits[0], i) for i in range(8, 16)]
    configs = [('uniform', None), ('age_4', 4), ('age_16', 16)]
    results = []
    for name, scale in configs:
        sampler = ReplaySampler(1024, 4096, age_scale=scale, seed=17)
        batches = []
        for step, (split, index) in enumerate(stream):
            # Serving/evaluation would precede this sampling call in a real trainer.
            draws, stats = sampler.sample(512, before_step=step)
            assert all(t.step < step for t in draws)
            if step: assert stats['sampled_tokens'] == 512
            stats.update(step=step, domain=split, mean_age=sum(step-t.step for t in draws)/len(draws) if draws else None,
                         same_domain_fraction=sum(t.record.startswith(split + ':') for t in draws)/len(draws) if draws else None)
            batches.append(stats)
            # These offsets enumerate response losses; actual anchor index is lo+offset.
            nresp = int(metadata[split]['hi'][index] - metadata[split]['lo'][index])
            sampler.ingest(f'{split}:{index}', nresp, step)
        results.append(dict(policy=name, config=sampler.config, sampled_tokens=sum(b['sampled_tokens'] for b in batches),
                            mean_effective_sample_count=sum(b['effective_sample_count'] for b in batches[1:])/23,
                            duplicate_tokens=sum(b['duplicate_tokens'] for b in batches), batches=batches))
    out = dict(kind='metadata-only sampler pilot; not a model experiment', seed=17,
               cache_files=[str(cache/(s+'_meta.pt')) for s in splits],
               stream='8 math, 8 code, 8 disjoint returning math records; cached response lengths',
               warning='No draft training, tau, acceptance, latency, or FLOP comparison measured.', results=results)
    Path(args.output).write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps([{k:r[k] for k in ('policy','sampled_tokens','mean_effective_sample_count','duplicate_tokens')} for r in results], indent=2))


if __name__ == '__main__': main()

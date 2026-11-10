"""Descriptive paired-prompt analysis; gated on exact live output equivalence."""
import argparse,json,random
from pathlib import Path
from paired_bootstrap import quantile


def analyze(data,draws=10000):
    if not data.get('output_equivalence') or not data.get('valid_for_speed_comparison') or len(data['rows'])!=8:
        raise ValueError('complete eight-prompt equivalent panel required')
    names=['frozen','all8','ffn'];prompts=[]
    for row in data['rows']:
        counts={name:sum(r['useful_tokens'] for r in row['runs'] if r['checkpoint']==name) for name in names}
        if len(set(counts.values()))!=1:raise ValueError('unequal useful output count')
        times={name:sum(r['seconds'] for r in row['runs'] if r['checkpoint']==name) for name in names}
        if any(not r['equals_target'] for r in row['runs'] if r['checkpoint'] in names):raise ValueError('output mismatch')
        prompts.append(dict(id=row['prompt']['id'],tokens=counts['frozen'],seconds=times))
    rng=random.Random(20261110);contrasts={}
    for candidate,baseline in [('all8','frozen'),('ffn','frozen'),('ffn','all8')]:
        ratio=sum(p['seconds'][baseline] for p in prompts)/sum(p['seconds'][candidate] for p in prompts)
        boot=[]
        for _ in range(draws):
            selected=[prompts[rng.randrange(len(prompts))] for _ in prompts]
            boot.append(sum(p['seconds'][baseline] for p in selected)/sum(p['seconds'][candidate] for p in selected))
        contrasts[candidate+'_vs_'+baseline]=dict(throughput_ratio=ratio,paired_prompt_ci95=[quantile(boot,.025),quantile(boot,.975)],
            prompt_ratios={p['id']:p['seconds'][baseline]/p['seconds'][candidate] for p in prompts})
    return dict(prompts=prompts,contrasts=contrasts,bootstrap_draws=draws,rng_seed=20261110,
        inference_only=True,caveats=['Eight fixed synthetic development prompts; descriptive prompt-cluster intervals, not population confirmation.',
          'Six repeated measurements per prompt stay together as one cluster, not48independent prompts.',
          'Previously trained NF4-cache checkpoints transferred to fp32two-GPUtarget; all training and swap/load/warmup costs excluded.',
          'No net online adaptation benefit or contemporary competitiveness claim.'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    if a.output.exists():raise ValueError('fresh output required')
    a.output.write_text(json.dumps(analyze(json.loads(a.input.read_text())),indent=2))


if __name__=='__main__':main()

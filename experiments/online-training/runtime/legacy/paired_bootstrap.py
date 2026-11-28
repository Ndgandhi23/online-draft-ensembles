"""Paired chronological-block descriptive intervals for development diagnostics.

Inputs are already aligned candidate-minus-baseline request differences per seed.
Resample paired differences, never candidate/baseline independently. Segment-wise
blocks retain regime composition. Streams sharing prompts must be reported
separately; these intervals do not make them independent replications.
"""
import argparse,json,math,random
from pathlib import Path


def quantile(values,q):
    values=sorted(values); position=(len(values)-1)*q
    lo=int(position); hi=min(lo+1,len(values)-1)
    return values[lo]+(position-lo)*(values[hi]-values[lo])


def paired_block_ci(seeds, *, block_length=10, segments=None, draws=10000, rng_seed=20261110):
    """Return per-seed and hierarchical seed+block percentile 95% intervals.

    Segments are fixed lengths, e.g. [40,40,40] for A-B-A; circular moving
    blocks are sampled independently inside each segment. Request counts stay
    fixed. Small seed counts and dev selection limit interpretation.
    """
    if not seeds or type(block_length) is not int or block_length<1 or draws<1:
        raise ValueError('nonempty seeds, positive block length/draws required')
    n=len(seeds[0]);segments=[n] if segments is None else list(segments)
    if n<1 or any(len(x)!=n for x in seeds) or sum(segments)!=n or any(x<1 for x in segments):
        raise ValueError('aligned nonempty seeds and exact segment lengths required')
    if any(not math.isfinite(v) for row in seeds for v in row):raise ValueError('nonfinite differences')
    rng=random.Random(rng_seed)
    def resample_mean(row):
        sample=[];off=0
        for size in segments:
            segment=row[off:off+size];drawn=[]
            while len(drawn)<size:
                start=rng.randrange(size)
                drawn.extend(segment[(start+j)%size] for j in range(min(block_length,size)))
            sample.extend(drawn[:size]);off+=size
        return sum(sample)/n
    def interval(samples):return [quantile(samples,.025),quantile(samples,.975)]
    per_seed=[dict(mean=sum(row)/n,ci95=interval([resample_mean(row) for _ in range(draws)])) for row in seeds]
    hierarchical=[]
    for _ in range(draws):
        hierarchical.append(sum(resample_mean(seeds[rng.randrange(len(seeds))]) for _ in seeds)/len(seeds))
    return dict(mean=sum(sum(row)/n for row in seeds)/len(seeds),ci95=interval(hierarchical),per_seed=per_seed,
                nseeds=len(seeds),requests_per_seed=n,segments=segments,block_length=block_length,
                bootstrap_draws=draws,rng_seed=rng_seed,
                caveat='Exploratory paired percentile interval; only three seeds weakly estimate between-seed uncertainty; no serving inference.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    if a.output.exists():raise ValueError('fresh output required')
    data=json.loads(a.input.read_text())
    result={str(b):paired_block_ci(data['differences_by_seed'],block_length=b,segments=data.get('segments')) for b in [5,10,20]}
    a.output.write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Causal token-reference replay; no tensor/model imports or hidden data access.

Call sample BEFORE ingesting the currently served batch. References identify loss
positions, not standalone input tokens: the trainer must restore each position's
causal context and mask all other losses. Sampling budgets count loss tokens.
Frozen-teacher anchors do not become stale when the draft changes. Recompute
recursive draft rollout features on every update from those anchors. Version lag
is an exploratory diagnostic proxy for cached draft features, not measured drift;
leave max_version_lag=None for frozen-teacher-only replay.
"""
from dataclasses import asdict, dataclass
from collections import Counter, deque
import copy
import math
import random


@dataclass(frozen=True)
class TokenRef:
    record: str
    offset: int
    step: int
    model_version: int


class ReplaySampler:
    def __init__(self, recent_capacity=2048, reservoir_capacity=8192,
                 recent_fraction=0.5, age_scale=None, max_version_lag=None, seed=0):
        if min(recent_capacity, reservoir_capacity) < 0:
            raise ValueError('capacities must be nonnegative')
        if not 0 <= recent_fraction <= 1:
            raise ValueError('recent_fraction must lie in [0, 1]')
        if age_scale is not None and (not math.isfinite(age_scale) or age_scale <= 0):
            raise ValueError('age_scale must be finite and positive')
        if max_version_lag is not None and max_version_lag < 0:
            raise ValueError('max_version_lag must be nonnegative')
        self.config = dict(recent_capacity=recent_capacity, reservoir_capacity=reservoir_capacity,
                           recent_fraction=recent_fraction, age_scale=age_scale,
                           max_version_lag=max_version_lag, seed=seed)
        self.recent = deque(maxlen=recent_capacity)
        self.reservoir = []
        self.seen = 0
        self.last_step = -1
        self.rng = random.Random(seed)

    def ingest(self, record, n_tokens, step, model_version=0):
        """Insert a previously served record, ordered by monotonic stream step."""
        if not isinstance(n_tokens, int) or n_tokens < 0:
            raise ValueError('n_tokens must be a nonnegative integer')
        if step < self.last_step or step < 0 or model_version < 0:
            raise ValueError('ingestion must be chronological with nonnegative versions')
        self.last_step = step
        for offset in range(n_tokens):
            token = TokenRef(str(record), offset, step, model_version)
            self.recent.append(token)
            self.seen += 1
            cap = self.config['reservoir_capacity']
            if len(self.reservoir) < cap:
                self.reservoir.append(token)
            elif cap:
                index = self.rng.randrange(self.seen)
                if index < cap:
                    self.reservoir[index] = token

    def sample(self, budget, before_step, model_version=0):
        """Draw exactly budget past loss positions with replacement, if eligible.

        Empty memory returns zero draws and explicit shortfall. A missing mixture
        component falls back to the other. Uniform reservoir sampling is the
        baseline; age_scale exponentially weights both components in stream steps.
        """
        if not isinstance(budget, int) or budget < 0:
            raise ValueError('budget must be a nonnegative integer')
        if before_step < 0 or model_version < 0:
            raise ValueError('step and model_version must be nonnegative')
        lag = self.config['max_version_lag']
        def eligible(t):
            return (t.step < before_step and t.model_version <= model_version
                    and (lag is None or model_version - t.model_version <= lag))
        pools = [[t for t in pool if eligible(t)] for pool in (self.recent, self.reservoir)]
        nr = int(budget * self.config['recent_fraction'] + 0.5)
        counts = [nr, budget - nr]
        if not pools[0]: counts = [0, budget]
        if not pools[1]: counts = [budget, 0]
        draws = []
        for pool, count in zip(pools, counts):
            if not pool or not count:
                continue
            scale = self.config['age_scale']
            # Shift exponents so even very old pools cannot underflow entirely.
            newest = max(t.step for t in pool)
            weights = None if scale is None else [math.exp((t.step - newest) / scale) for t in pool]
            draws.extend(self.rng.choices(pool, weights=weights, k=count))
        self.rng.shuffle(draws)
        multiplicity = Counter(draws)
        n = len(draws)
        stats = dict(requested_tokens=budget, sampled_tokens=n, shortfall=budget-n,
                     unique_tokens=len(multiplicity), duplicate_tokens=n-len(multiplicity),
                     effective_sample_count=(n*n/sum(v*v for v in multiplicity.values()) if n else 0.0),
                     recent_draws=counts[0] if pools[0] else 0,
                     reservoir_draws=counts[1] if pools[1] else 0,
                     eligible_recent=len(pools[0]), eligible_reservoir=len(pools[1]),
                     staleness_proxy='model_version_lag' if lag is not None else None)
        return draws, stats

    def state_dict(self):
        return copy.deepcopy(dict(config=self.config, recent=[asdict(t) for t in self.recent],
                                  reservoir=[asdict(t) for t in self.reservoir], seen=self.seen,
                                  last_step=self.last_step, rng=self.rng.getstate()))

    @classmethod
    def from_state_dict(cls, state):
        obj = cls(**state['config'])
        obj.recent.extend(TokenRef(**t) for t in state['recent'])
        obj.reservoir = [TokenRef(**t) for t in state['reservoir']]
        obj.seen, obj.last_step = state['seen'], state['last_step']
        def tuples(value):
            return tuple(map(tuples, value)) if isinstance(value, (tuple, list)) else value
        obj.rng.setstate(tuples(state['rng']))
        return obj

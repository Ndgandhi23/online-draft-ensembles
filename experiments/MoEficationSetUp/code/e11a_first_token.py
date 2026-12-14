"""Rescore first-token top-1 agreement for the three E11a slide configurations.

Run with the E11 cache and a GPU. Writes results/e11a_first_token.json.
Uses the original simulator's start positions, teacher labels, and test-set weighting.
"""
import json
from pathlib import Path

import numpy as np
import torch

import e11a_train as e11
import e6_sim as sim
from e11_lora import LoraHead, load_trunk


@torch.no_grad()
def score_split(head, lm, items, expected_counts, saved_tree):
    rates = []
    checked = False
    for (split, idx), expected, tree in zip(items, expected_counts, saved_tree, strict=True):
        data = sim.seq_data(*e11.get_set(split), idx)
        if data is None:
            assert expected == 0 and np.isnan(tree)
            continue
        features, tokens, starts, target = data
        assert len(starts) == expected
        prefix = sim.prefix(head, features[:-1], tokens[1:])
        hits = 0
        for start, labels in zip(starts.split(256), target.split(256)):
            predicted = sim.topk_ids(lm, prefix[2][start])[:, 0]
            hits += (predicted == labels[:, 0]).sum().item()
        if not checked:
            # Reproduce an archived tree score to check checkpoint and prompt alignment.
            total = sum(sim.run_seq([head], lm, [prefix], start, labels).sum().item()
                        for start, labels in zip(starts.split(256), target.split(256)))
            assert np.isclose(total / len(starts), tree), (idx, total / len(starts), tree)
            checked = True
        rates.append(hits / len(starts))
    return np.array(rates)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    results = Path(e11.RES)
    run = json.loads((results / 'e11a_main.json').read_text())
    args = run['args']
    test_sets = json.loads(args['test_map'])
    assert args['test_stride'] == 1 and args['test_n'] is None
    archive = np.load(results / 'e11a_main.npz')
    lm = e11.get_lm().float()
    output = {}
    paired = {}
    for arm in ('TRUNK', 'MT-wide', 'EXP-oracle'):
        rank = args['rank']
        size = rank * len(test_sets) if arm == 'MT-wide' else rank
        head = LoraHead(load_trunk(args['init']), r=size, K=1, alpha=rank)
        splits = {}
        offset = 0
        for regime_id, regime in enumerate(run['regimes']):
            if arm == 'EXP-oracle' or (arm == 'MT-wide' and regime_id == 0):
                name = 'MTwide' if arm == 'MT-wide' else f'EXP_{regime}'
                head.unmerge()
                state = torch.load(Path(e11.CACHE) / 'ckpt' / f'e11a_main_{name}.pt')
                head.load_state(0, state)
                head.merge(0)
            for split in test_sets[regime]:
                items = e11.exact_items(split)
                rows = slice(offset, offset + len(items))
                assert (archive['regime_idx'][rows] == regime_id).all()
                counts = archive[f'{arm}__n'][rows]
                rates = score_split(head.head, lm, items, counts, archive[f'{arm}__tree'][rows])
                splits[split] = dict(top1=rates.mean(), prompts=len(items), scored=len(rates),
                                     starts=int(counts.sum()))
                paired[arm, split] = rates
                offset += len(items)
                print(arm, split, splits[split], flush=True)
        assert offset == len(archive['regime_idx'])
        regime_means = [np.mean([splits[s]['top1'] for s in group]) for group in test_sets.values()]
        output[arm] = dict(macro_top1=np.mean(regime_means), splits=splits)
        del head
    rng = np.random.default_rng(0)
    domain_samples = []
    for group in test_sets.values():
        split_samples = []
        for split in group:
            diff = paired['EXP-oracle', split] - paired['MT-wide', split]
            split_samples.append(rng.choice(diff, (2000, len(diff))).mean(axis=1))
        domain_samples.append(np.mean(split_samples, axis=0))
    output['expert_minus_generalist_95ci'] = np.percentile(
        np.mean(domain_samples, axis=0), [2.5, 97.5]).tolist()
    (results / 'e11a_first_token.json').write_text(json.dumps(output, indent=2) + '\n')
    print({arm: data['macro_top1'] for arm, data in output.items() if isinstance(data, dict)})
    print('paired 95% CI', output['expert_minus_generalist_95ci'])


if __name__ == '__main__':
    main()

"""Compare score semantics using fresh reference rollouts, before fitting any critic.

Use identical held-out contexts, actions and exogenous rollouts to quac.policy_audit.
The reference distribution is empirical. The procedure has access to a simulator.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from quac import reach
from quac.core import Agent, action_rank
from quac.policy_audit import mc_cost


def measures(c):
    # Costs are integer ticks. Smaller costs are better. Common random numbers
    # reduce noise when comparing action means. For the win rule the empirical
    # candidate and reference distributions are multiplied independently.
    logged = c[:, -1]
    refs = c[:, :-1]
    mean = logged.mean(axis=1)
    ref_means = refs.mean(axis=2)
    def score(population):
        return ((population > mean[:, None]) + 0.5 * (population == mean[:, None])).mean(1)
    population = refs.reshape(len(c), -1)
    win = []
    for row, samples in zip(population, logged):
        ordered = np.sort(row)
        left = np.searchsorted(ordered, samples, 'left')
        right = np.searchsorted(ordered, samples, 'right')
        win.append(1 - (left + right).mean() / (2 * len(row)))
    return dict(expected=score(ref_means), pooled=score(population), win=np.asarray(win))


@torch.no_grad()
def one(seed, base, follow):
    data = reach.generate(seed + 60000, 256, history=3, timing=True)
    rng = np.random.default_rng(seed + 61000)
    ix = rng.choice(len(data['obs']), 128, replace=False)
    obs, actions = data['obs'][ix], data['actions'][ix]
    start = obs[:, -10:-8] * reach.HIGH
    goal = start + obs[:, -4:-2] * reach.HIGH
    refs = reach._behavior(rng, start.repeat(64, axis=0), goal.repeat(64, axis=0), 2)
    all_a = np.concatenate([refs.reshape(128, 64, 2, 2), actions[:, None]], axis=1)
    g = np.random.default_rng(seed + 63000)
    costs = np.concatenate([mc_cost(obs[i:i+8], all_a[i:i+8], g, 64) for i in range(0,128,8)])
    d = measures(costs)
    for name, sl in [('first',slice(0,32)), ('last',slice(32,64))]:
        d.update({k+'_'+name: v for k,v in measures(costs[...,sl]).items()})
    for name in ['quac','power','returns','shared','win']:
        path = (base if name in ('quac','returns') else follow) / f'time-{name}-{seed}.pt'
        net = Agent.load(path)
        z = net.features(torch.from_numpy(obs))
        eq = net.q(torch.cat((z,torch.from_numpy(actions).flatten(1)), -1)).softmax(-1)
        ev = net.v(z).softmax(-1)
        d['learned_'+name] = action_rank(eq,ev,net.support,.5,net.cfg.ranking).numpy()
    return [dict(seed=seed, row=i, **{k: float(v[i]) for k,v in d.items()}) for i in range(128)]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--follow', type=Path, required=True)
    p.add_argument('--rank-table', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with args.rank_table.open() as f:
        saved = {(int(r['seed']),r['variant']):r for r in csv.DictReader(f) if float(r['q'])==0}
    rows = []
    for seed in range(5):
        data = one(seed,args.base,args.follow)
        def avg(k):
            return np.mean([r[k] for r in data])
        np.testing.assert_allclose(avg('expected'),float(saved[seed,'logged']['rank']), atol=1e-8)
        for m in ('quac','power','returns','shared','win'):
            mae = np.mean([abs(r['learned_'+m]-r['expected']) for r in data])
            np.testing.assert_allclose(mae,float(saved[seed,m]['mc_rank_mae']),atol=1e-7)
        rows.extend(data)
    with args.out.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('All five logged-action ranks and 25 learned score errors matched.')
    for k in ('expected','pooled','win'):
        for obs in [k]+['learned_'+m for m in ('quac','power','returns','shared','win')]:
            print(k,obs,'MAE',round(np.mean([abs(r[k]-r[obs]) for r in rows]),4),
                  'top',sum(r[obs]>=.9 for r in rows))

"""Repeat the implicit label comparison on new draws at the same states."""
import argparse
import csv
from pathlib import Path

import numpy as np

from formulas import measures, mc_cost, reach


def repeat(seed):
    data = reach.generate(seed + 60000, 256, history=3, timing=True)
    ix = np.random.default_rng(seed + 61000).choice(len(data['obs']), 128, replace=False)
    obs, actions = data['obs'][ix], data['actions'][ix]
    start = obs[:, -10:-8] * reach.HIGH
    goal = start + obs[:, -4:-2] * reach.HIGH
    rng = np.random.default_rng(seed + 89000)
    refs = reach._behavior(rng, start.repeat(128, axis=0), goal.repeat(128, axis=0), 2)
    all_a = np.concatenate([refs.reshape(128, 128, 2, 2), actions[:, None]], axis=1)
    g = np.random.default_rng(seed + 90000)
    out = []
    for pos in range(0, 128, 4):
        costs = mc_cost(obs[pos:pos+4], all_a[pos:pos+4], g, 256)
        scores = measures(costs)
        for k, index in [('left',slice(0,128)),('right',slice(128,256))]:
            scores.update({m+'_'+k:v for m,v in measures(costs[...,index]).items()})
        # How often can ties alone change membership of the upper decile?
        y = costs[:, -1].mean(-1,keepdims=True)
        for m,a in [('expected', costs[:,:-1].mean(-1)),('pooled',costs[:,:-1].reshape(len(y),-1))]:
            scores[m+'_strict'] = (a > y).mean(1)
            scores[m+'_inclusive'] = (a >= y).mean(1)
        out.extend(dict(seed=seed,row=pos+i,**{k:float(v[i]) for k,v in scores.items()}) for i in range(4))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    with args.out.open('w',newline='') as f:
        for seed in range(5):
            rows = repeat(seed)
            if not seed:
                w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
                w.writeheader()
            w.writerows(rows)
            f.flush()
            print('Refined seed',seed,flush=True)

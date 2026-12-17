"""Replay identical training, recording all the actor requests and weights.
Launch with the v0.2.0 quac package importable, and both archives extracted.
"""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from quac import core, pendulum, reach
from quac.benchmark import digest_data


def run(job):
    folder, task, method, seed = job
    name = f'{task}-{method}-{seed}'
    config = json.loads((folder / f'{name}.json').read_text())
    torch.set_num_threads(1)
    gen = pendulum.generate if task == 'pendulum' else reach.generate
    options = {} if task == 'pendulum' else dict(history=config['history'], timing=True)
    data = gen(config['data_seed'], config['episodes'], **options)
    assert digest_data(data) == config['data_sha256'], name
    samples, logs = [], []
    original = core.labels

    def inspect(rank, mode, p_zero, draws):
        q, weight = original(rank, mode, p_zero, draws)
        samples.append(torch.stack((rank, q, weight), 0))
        return q, weight

    core.labels = inspect
    try:
        model = core.train(data, core.Config(**config['config']), seed=seed, steps=config['steps'],
                           batch=config['batch'], callback=logs.append)
    finally:
        core.labels = original
    target = core.Agent.load(folder / f'{name}.pt')
    state = model.state_dict()
    assert logs == config['log'], (name, 'log mismatch')
    assert all(torch.equal(state[k], v) for k, v in target.state_dict().items()), (name, 'model mismatch')
    r, q, w = torch.stack(samples, 1).numpy()
    w = w.astype('float64')
    assert q.shape == (3000, 256) and np.isfinite(w).all()
    rows = []
    for lo, hi in [(0,3000),(0,1000),(1000,2000),(2000,3000)]:
        qq, ww, rr = q[lo:hi], w[lo:hi], r[lo:hi]
        for threshold in (.6,.8,.85,.9,.95):
            hit = qq >= threshold
            weights = ww[hit]
            mass = weights.sum()
            ss = np.square(weights).sum()
            rows.append(dict(task=task, method=method, seed=seed, first=lo+1, last=hi,
                             threshold=threshold, draws=rr.size, max_rank=rr.max(), max_q=qq.max(),
                             scores=(rr>=threshold).sum(), requests=hit.sum(), positive=(weights>0).sum(),
                             steps_with_positive=((ww>0)&hit).any(axis=1).sum(), sum_weights=ww.sum(),
                             mass=mass, share=mass/ww.sum(), sum_squares=ss,
                             ess=(mass**2/ss if ss else 0)))
    return name, rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--follow', type=Path, required=True)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    jobs = [(args.base if m=='quac' or (m=='returns' and t=='time') else args.follow,t,m,i)
            for m in ['shared','power','quac','returns','win'] for t in ['pendulum','time'] for i in range(5)]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as ex, args.out.open('x', newline='') as out:
        for index,(name, rows) in enumerate(ex.map(run,jobs)):
            if not index:
                writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
                writer.writeheader()
            writer.writerows(rows)
            out.flush()
            print(round(time.monotonic()-start), name, 'q>=.9', rows[3]['requests'], 'mass', round(rows[3]['share'],6),flush=True)

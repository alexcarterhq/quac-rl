"""Verify coverage. Regenerate the numerical summary used by the website."""
import csv
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(file):
    with (ROOT / file).open() as f:
        return list(csv.DictReader(f))


def labels():
    for file in ('formulas.csv','refined.csv'):
        data = read(file)
        assert [(int(r['seed']),int(r['row'])) for r in data] == [(s,i) for s in range(5) for i in range(128)]
        def arr(k):
            return np.array([float(r[k]) for r in data])
        print(file)
        for k in ('expected','pooled','win'):
            a = arr(k)
            left,right = ('left','right') if file=='refined.csv' else ('first','last')
            print(k,'high',sum(a>=.9),'overlap',sum((a>=.9)&(arr('expected')>=.9)),
                  'split MAE',abs(arr(k+'_'+left)-arr(k+'_'+right)).mean(),
                  'vs expected',abs(a-arr('expected')).mean())
            if file=='formulas.csv':
                print('learned MAE', {m:round(abs(a-arr('learned_'+m)).mean(),4)
                                       for m in ('quac','power','returns','shared','win')})
        if file=='refined.csv':
            for rule in ('strict','inclusive'):
                x,y = (arr(k+'_'+rule)>=.9 for k in ('expected','pooled'))
                print(rule,x.sum(),y.sum(),(x&y).sum())
            for k,v in [('expected','pooled'),('pooled','expected')]:
                strong = (arr(k+'_strict')>=.9) & (arr(v+'_inclusive')<.9)
                print(k,'only for all ties',strong.sum(),'by seed',strong.reshape(5,-1).sum(1))


def training():
    data=read('requests.csv')
    methods=('quac','shared','returns','win','power')
    expected={(task,m,i,a,b,t) for m in methods for task in ('time','pendulum')
              for i in range(5) for a,b in [(1,3000),(1,1000),(1001,2000),(2001,3000)]
              for t in (.6,.8,.85,.9,.95)}
    keys=[(r['task'],r['method'],int(r['seed']),int(r['first']),int(r['last']),float(r['threshold'])) for r in data]
    assert len(set(keys))==len(keys) and set(keys)==expected
    by_key=dict(zip(keys,data))
    for task,m,i,a,b,t in expected:
        if b-a!=2999:
            continue
        full = by_key[task,m,i,a,b,t]
        parts = [by_key[task,m,i,j+1,j+1000,t] for j in (0,1000,2000)]
        for k in ('draws','scores','requests','positive','sum_weights','mass','sum_squares','steps_with_positive'):
            np.testing.assert_allclose(float(full[k]),sum(float(x[k]) for x in parts),rtol=1e-10)
        assert int(full['draws'])==768000
        for k in ('max_q','max_rank'):
            assert float(full[k])==max(float(x[k]) for x in parts)
    out={}
    for task in ('time','pendulum'):
        for m in methods:
            runs=[by_key[task,m,i,1,3000,.9] for i in range(5)]
            def total(k):
                return sum(float(r[k]) for r in runs)
            mass=total('mass')
            s=dict(draws=int(total('draws')),peak=max(float(r['max_q']) for r in runs),
                   requests=int(total('requests')),positive=int(total('positive')),
                   updates=int(total('steps_with_positive')),share=mass/total('sum_weights'),
                   ess=mass**2/total('sum_squares') if mass else 0)
            out[task+'_'+m]=s
            print(task,m,s)
    return out


if __name__ == '__main__':
    labels()
    summary=training()
    js='window.SUPPORT='+json.dumps(summary,indent=2,allow_nan=False)+';\n'
    (ROOT.parents[2]/'docs'/'support.js').write_text(js)

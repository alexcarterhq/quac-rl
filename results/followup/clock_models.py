"""Compare candidate reset rules on numerical readings of the published table-clearing plot."""
import csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def read(name):
    with (ROOT/'chart'/name).open() as f:return list(csv.DictReader(f))

def compare():
    # The three displays use different y axes. All predictor families get
    # their own intercept and nonnegative scale on each training fold.
    coordinates=read('trace.csv')
    strips=read('segments.csv')
    blocks=[(int(x['x0']),int(x['x1'])) for x in strips if x['source']=='table' and x['frame']=='0' and x['y']=='1057']
    parents=[(int(x['x0']),int(x['x1'])) for x in strips if x['source']=='table' and x['frame']=='0' and x['y']=='973']
    ends=[e for _,e in parents]
    assert len(blocks)==16 and len(ends)==4
    for frame in (0,439,878):
        trace={int(x['x']):float(x['y']) for x in coordinates if x['clip']=='table'
               and x['frame']==str(frame) and x['y']}
        for margin in (3,8,12):
            points=[]
            for j,(left,right) in enumerate(blocks):
                for x in range(left+margin,right+1-margin):
                    if x not in trace:continue
                    coarse=next(z for z in ends if z>=right)
                    points.append([j,trace[x],ends[-1]-x,coarse-x,right-x,
                                   (coarse-x)/(coarse-parents[ends.index(coarse)][0]),
                                   (right-x)/(right-left)])
            a=np.array(points)
            for col,model in enumerate(('episode','coarse','fine','coarse_fraction','fine_fraction'),start=2):
                errors=[]
                for j in range(16):
                    test=a[:,0]==j
                    y,x=a[:,1],a[:,col]
                    tx,ty=x[~test],y[~test]
                    beta=max(0.,((tx-tx.mean())*(ty-ty.mean())).sum()/((tx-tx.mean())**2).sum())
                    pred=ty.mean()+beta*(x[test]-tx.mean())
                    errors.append(np.abs(pred-y[test]))
                yield dict(frame=frame,margin=margin,model=model,n_pixels=len(a),
                           macro_mae_px=np.mean([e.mean() for e in errors]),
                           pixel_mae_px=np.concatenate(errors).mean(),
                           median_block_mae_px=np.median([e.mean() for e in errors]))
if __name__=='__main__':
    rows=list(compare())
    with (ROOT/'clocks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f, lineterminator="\n", fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for r in rows:
        if r['margin']==8:print(r['frame'],r['model'],round(r['macro_mae_px'],2),round(r['pixel_mae_px'],2))

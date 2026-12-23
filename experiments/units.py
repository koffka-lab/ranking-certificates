"""Descriptive paired uncertainty. Resample all repeat observations within a roster together."""
import csv,json,numpy as np
from pathlib import Path
rows=list(csv.DictReader(open('Margin.csv')))
out={}
for group in ['ordinary','target']:
    rng=np.random.default_rng(5521)
    counts=[]
    for i in range(16):
        data=[r for r in rows if r['design']==group and r['output']=='panel' and r['roster']=='gait%02d'%i]
        counts.append([len(data)]+[sum(int(r[f]) for r in data) for f in ('directions','samePool','reversals','sameRev','change','strict')])
    c=np.array(counts)
    totals=c[rng.integers(0,16,(20000,16))].sum(1)
    def stats(A):
        n,x,y,v,w,d,e=A.T
        return 100*np.array([x/128-y,v/128-w,d-y,e-w])/n
    x=stats(c.sum(0));lo,hi=np.percentile(stats(totals),[2.5,97.5],axis=1)
    out[group]=dict(zip(('directionMinusPool','strictDirectionMinusPool','allMinusPool','strictAllMinusPool'),np.round(np.stack([x,lo,hi],1),6).tolist()))
print(out)
Path('Intervals.json').write_text(json.dumps(out,indent=2))


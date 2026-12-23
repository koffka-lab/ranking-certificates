"""Aggregate only the restricted panels, accounting for unequal target counts per roster."""
import json,csv,collections
from pathlib import Path
import numpy as np
def rows(file):
    with open(file)as f:
        return [{k:int(v)if v.isdigit()else v for k,v in z.items()}for z in csv.DictReader(f)]
def js(f):return json.loads(Path(f).read_bytes())
def summarize():
    t=js("small/Table.json");w=rows("small/Trials.csv");h=rows('small/Hits.csv')
    assert all(r['unclipped']==r['A'] for r in w)
    out={}
    for n,q,k in [('walk',8,5),('eye',8,8),('eye',22,8)]:
        z=[r for r in h if r['source']==n and r['q']==q]
        x=np.array([list(r.values())[4:]for r in z])
        assert len(x)==2*q*q
        out[n+str(q)]=np.round(100*x.mean(0)/k,4).tolist()
    for g,group in [('ordinary',[r for r in w if r['law']in ('spread','linked','replace','one')]),('stress',[r for r in w if r['law']not in ('spread','linked','replace','one')])]:
        out[g]={k:sum(r[k]for r in group)for k in ('initial','v0','v_adaptive','v_prefix','A','B','adaptive','prefix')}
        out[g].update(worlds=collections.Counter(r['worlds']for r in group if r['q']==8),outputs=collections.Counter(r['outputs']for r in group if r['q']==22),multi=collections.Counter(r['law']for r in group if r['worlds']>1))
    l=rows('large/Trials.csv');z=js('large/input/gait.json')['blocks']
    out['gait']=dict(lists=sum(v['lists']for v in z.values()),ties=sum(v['ties']for v in z.values()),delta=max(v['max_error']for v in z.values()))
    for d in ['ordinary','target']:
        a=[r for r in l if r['mode']=='panel'and r['design']==d]
        Z=np.array([[sum(f(r)for r in a if r['tag']==name)for f in [lambda r:1,lambda r:r['prefix']-r['adaptive'],lambda r:r['greedyDif']>0,lambda r:r['pluralDif']>0,lambda r:r['classes']>1,lambda r:r['A']<r['B']]]for name in z])
        boot=Z[np.random.default_rng(5521).integers(0,16,(20000,16))].sum(axis=1)
        out['gait'+d]=dict(bootstrap=np.round(np.quantile(boot[:,1:]/boot[:,:1],[.025,.975],axis=0),6).tolist(),rates=np.round(Z.sum(0)[1:]/len(a),6).tolist(),runs=Z[:,0].tolist(),settled_plural_errors=sum(r['pluralDif']>0 and r['classes']==1 for r in a))
    return out
if __name__=='__main__':
    out=summarize();print(out)
    Path('Outcomes.json').write_text(json.dumps(out,indent=2))


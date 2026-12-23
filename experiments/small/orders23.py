"""Post hoc fixed schedule sensitivity on recorded potential replies. No optimization on reference labels."""
from pathlib import Path
import json,numpy as np,sys,os,itertools
from collections import Counter
from fractions import Fraction
sys.path.insert(0,os.getcwd())
from verify23 import readcsv,get,board
from policy23 import fixed
def do(n,q):
    p='input/'+n;name='proof/'+n+str(q);Q=get(p+'.json')['q']
    I=[i*Q+j for i in range(q)for j in range(q)]
    with np.load(p+'_draws.npz')as a:Y=a['yes'][:,I];C=a['cost'][:,I]
    tasks=[r for a in ['plans','targets'] for r in get(p+'_'+a+'.json')if r['q']==q]
    W=get(name+'.json')
    with np.load(name+'.npz')as z:K=z['mask']
    rows=[r for r in readcsv('Trials.csv')if r['q']==q and r['tag']==n]
    result=[Counter(),Counter()]
    for i,(w,r,a)in enumerate(zip(W,rows,tasks)):
        if r['outputs']==1:continue
        s,u,g=w['s'],w['u'],w['g'];z=fixed(s,u,g)
        y=Y[r['stream']].copy();c=C[r['stream']].copy()
        for e,h,j,b in a['force']:y[e,h,j]=b;c[e,h,j]=59 if b else 46
        m=np.unpackbits(K[i])[:y.size].reshape(y.shape).astype(bool)
        X=np.stack([board(x,q,r['k'],y.shape)for x in w['W']])
        blocks=[]
        for a0,f in enumerate(X):
            V=(X.sum(0)==1)&f&~m
            blocks.append(list(zip(y[V][:z[a0]],3*c[V][:z[a0]])))
        def replay(order):
            wt=s.copy();cost=t=0
            for j in order:
                for b,v in blocks[j]:
                    wt=[x-int((k==j)!=b)for k,x in enumerate(wt)]
                    cost+=int(v);t+=1
                    cats={g[k]for k,x in enumerate(wt)if x>0}
                    if len(cats)<=1:assert len(cats)==1;return cost,t
            assert False
        scores=[replay(j)for j in itertools.permutations(range(len(z)))]
        assert scores[0]==(r['v_prefix']-r['v0'],r['prefix'])
        out=result[int(r['law']in ['controlled','natural_priority'])]
        out['ordinaryOrder']+=scores[0][0];out['reversed']+=scores[-1][0]
        out['permMean']+=Fraction(sum(x[0]for x in scores),len(scores))
        out['permQuestions']+=Fraction(sum(x[1]for x in scores),len(scores))
        out['adaptive']+=r['v_adaptive']-r['v0']
    return [{k:float(v)for k,v in z.items()}for z in result]
if __name__=='__main__':
    vals={n+str(q):do(n,q)for n,q in [('walk',8),('eye',8),('eye',22)]}
    print(vals);Path('Orders.json').write_text(json.dumps(vals,indent=2))

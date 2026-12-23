"""Independent finite proof via row/column permutation orbits, with explicit paths."""
from pathlib import Path
import itertools,collections,json,numpy as np,math
def quotient(q):
    # Encode rows as bit vectors. Column permutations are independent of row sorting.
    P=np.array(list(itertools.permutations(range(q))))
    entries=np.arange(1<<q)[:,None]>>np.arange(q)&1
    lut=(entries[:,P]@(1<<np.arange(q))).astype('i2')
    weight=1<<(q*np.arange(q))
    hist=collections.Counter()
    iterator=itertools.combinations_with_replacement(range(1<<q),q)
    while batch:=list(itertools.islice(iterator,2048)):
        A=np.array(batch);B=lut[A].transpose(0,2,1)
        key=(np.sort(B,axis=2).astype('i4')@weight).min(1)
        for c,v in zip(key.tolist(),batch):
            hist[c]+=math.factorial(q)//math.prod(math.factorial(x)for x in collections.Counter(v).values())
    assert sum(hist.values())==1<<(q*q)
    return hist
def checks(q,hist):
    cells=range(q*q);pairs=[(j//q,j%q)for j in cells]
    change=[{i for i,(a,b)in enumerate(pairs)if a==x or b==y}for x,y in pairs]
    records=[];reverse_needed=0
    for code,multiplicity in sorted(hist.items()):
        E={j for j in cells if code>>j&1}
        def path(rem,order,t):
            if not rem:
                final=list(order)
                for a in order[::-1]:
                    if set().union(*(change[z]for z in final if z!=a))>=E:final.remove(a)
                if len(final)<=t:return order,final
                return None
            values=[len(rem&c)for c in change];m=max(values)
            for h,w in enumerate(values):
                if w==m:
                    sol=path(rem-change[h],order+[h],t)
                    if sol is not None:return sol
        # Cover by choosing t rows and t columns, extending smaller covers freely.
        for t in range(q+1):
            subsets=list(itertools.combinations(range(q),t))
            if any(all(a//q in X or a%q in Y for a in E)for X in subsets for Y in subsets):break
        route,selected=path(E,[],t)
        assert len(selected)==t and set().union(*(change[z]for z in selected))>=E
        records.append([code,multiplicity,t,route,selected])
    return records
if __name__=='__main__':
    out={}
    for q in [4,5]:
        h=quotient(q);out[str(q)]=checks(q,h);print('PASS',q,len(h),sum(h.values()),flush=True)
    Path('OrbitWitness.json').write_text(json.dumps(out,separators=(',',':')))

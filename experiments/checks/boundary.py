"""Independent recurrence on ALL labelled edge sets. No orbit file, tie search or previous solver."""
from pathlib import Path
from itertools import product,combinations
import numpy as np,json,time
def labelled(n):
    N=1<<(n*n)
    # The mask to keep after buying a given row-column pair.
    keep=np.array([sum(1<<(n*a+b) for a,b in product(range(n),repeat=2)
                        if a!=i and b!=j) for i,j in product(range(n),repeat=2)],np.int32)
    wt=np.empty(N,np.uint8)
    for i in range(0,N,1<<19):
        block=wt[i:i+(1<<19)]
        block[:]=np.bitwise_count(np.arange(i,i+len(block),dtype='i4'))
    d=np.full(N,99,'u1');g=d.copy()
    d[0]=g[0]=0
    # d = unconstrained shortest cover, g = shortest path using only maximum gain, NO trimming.
    for k in range(1,n*n+1):
        deck=np.flatnonzero(wt==k).astype(np.int32)
        for start in range(0,len(deck),65536):
            x=deck[start:start+65536]
            best=np.full(x.shape,99,'u1')
            # Encode (remaining edge count, length in residual instance) lexicographically.
            opt=np.full(x.shape,32000,'i2')
            for m in keep:
                y=x&m
                np.minimum(best,d[y],out=best)
                np.minimum(opt,wt[y].astype('i2')*128+g[y],out=opt)
            d[x]=best+1
            g[x]=(opt%128)+1
        assert np.max(g[deck])<=n
    gap=int(np.count_nonzero(d!=g))
    hist=np.bincount(d).tolist()
    assert gap==0 and sum(hist)==N
    return dict(n=n,masks=N,different=gap,optimal_size_histogram=hist)
def obstruction(n):
    rows=((1,),(5,),(1,3,5),(3,4,6),(2,3,4),(4,6))
    F={(a+1,b)for a,bs in enumerate(rows) for b in bs}
    indices=range(1,n+1);U=set(product(indices,repeat=2))
    # Independent scoring by full recomputation of actual hits. Slots are one-based.
    moves=[None]+list(product([0,1],indices,[2,3]))
    k=0;violations={}
    def hits(a,b,x,y):
        return tuple(int(y==(1 if (a,b)not in F or x!=2 else (2 if m==0 else 3)))for m in range(7))
    # All reverse rules are identical. A directed tie can only break in a forward panel.
    for a,x in [(0,1)]+list(product(indices,[2,3])):
        for b,y in [(0,1)]+list(product(indices,[2,3])):
            if a==b==0:continue
            k+=1
            changed={(i,j)for i,j in U if len(set(hits(i,j,x if a==i else 1,y if b==j else 1)))>1}
            if changed:
                assert changed=={(a,b)}
                violations[a,b]=violations.get((a,b),0)+1
    assert violations=={p:2 for p in F}
    def after(links):
        return {(a,b)for a,b in F if all(a!=x and b!=y for x,y in links)}
    assert not after([(4,1),(5,3),(6,5)])
    assert all(after(p) for p in combinations(U,2))
    def rec(path):
        rem=after(path)
        if not rem:
            assert len(path)==4 and path[:2]==[(3,4),(5,6)]
            assert all(after(path[:i]+path[i+1:])for i in range(4))
            return 1
        counts={p:len(after(path+[p]))for p in U}
        best=min(counts.values())
        return sum(rec(path+[p])for p,nleft in counts.items() if nleft==best)
    count=rec([])
    assert count==6*(2*n-1)
    return dict(q=n,nominations_tested=k,threats=sum(violations.values()),best=3,all_greedy=4,paths=count,all_indispensable=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    r={'labelled':[],'witness':[]}
    for n in range(1,6):
        t=time.time();b=labelled(n);print(b,round(time.time()-t,1),flush=True);r['labelled'].append(b)
    for n in [6,7,8]:
        b=obstruction(n);print(b,flush=True);r['witness'].append(b)
    Path(__file__).with_suffix('.json').write_text(json.dumps(r,indent=2))

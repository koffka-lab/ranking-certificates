"""Brute force with two overlap sizes. No localization or pruning in the reference search."""
import sys,json,itertools as it
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'checks'))
from boards import boards
def one(q,n):
    D=list(boards(q,n))
    def split(b):return (b&((1<<64)-1),b>>64)
    A,B=np.array([split(b)for x,b in D],np.uint64).T.copy()
    k=np.array([len(x[0])for x,b in D])
    a=n*n;panels=[*range(q),*range(q,q*q,q)]
    sequence=panels+[i for i in range(q*q)if i not in panels]
    keep=set()
    stats=dict(assignments=len(D),runs=0,unique=0,applicable=0,withSingle=0,withDouble=0,otherOverlap=0)
    for s,(x,b) in enumerate(D):
        if n==3 and any(u!=x[0]for u in x):continue
        if n==3 and x[0]!=tuple(range(len(x[0]))):continue
        errors=[sum(1<<i for i in r)for t in range(q)for r in it.combinations(range(a*q*q),t)]
        for flip in errors:
            stats['runs']+=1
            y=b^flip;paid=pos=0;counts=[]
            for e in sequence:
                if len(counts)==2*q-1:est=sorted(counts)[q-1]
                l=r=0
                for i,j in it.product(range(n),repeat=2):
                    if l>>i&1 or r>>j&1:continue
                    z=1<<(a*e+n*i+j)
                    paid|=z
                    if y&z:
                        pos|=z;l|=1<<i;r|=1<<j
                        if len(counts)>=2*q-1 and l.bit_count()==est:break
                counts.append(l.bit_count())
            assert est==k[s]
            if (paid,pos)in keep:continue
            keep.add((paid,pos));stats['unique']+=1
            p0,p1=split(paid);b0,b1=split(pos)
            dist=np.bitwise_count((A&p0)^b0)+np.bitwise_count((B&p1)^b1)
            ids=np.flatnonzero(dist<=q);alt=ids[k[ids]!=est]
            if len(alt):stats['otherOverlap']+=1
            if any(sum(abs(t-h)if e<2*q-1 else max(0,t-h)for e,t in enumerate(counts))<=q for h in range(1,n)if h!=est):continue
            assert not len(alt)
            stats['applicable']+=1
            i=min(ids,key=lambda z:dist[z])
            diff={int(np.bitwise_count(A[j]^A[i]))+int(np.bitwise_count(B[j]^B[i]))for j in ids}
            # At fixed overlap these full distances characterize the two allowed moves.
            assert diff<={0,2*q,4*q-2}
            stats['withSingle']+=int(2*q in diff)
            if 4*q-2 in diff:
                assert dist[i]==q-1
                stats['withDouble']+=1
    return stats
if __name__=='__main__':
    x={str(n):one(3,n)for n in (2,3)}
    print(x);Path('Tiny.json').write_text(json.dumps(x,indent=2))


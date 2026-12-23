"""Complete cut enumeration and unrestricted small-roster generation. No imports from the biometric calculation."""
from pathlib import Path
from itertools import combinations,permutations
import json,numpy as np,collections,math
def masks():
    E=[(i,j+4)for i in range(4)for j in range(4)]
    D=collections.Counter();C=collections.Counter()
    for m in range(8):
        for J in combinations(range(16),m):
            group=list(range(8));D['examined']+=1
            for e,(a,b)in enumerate(E):
                if e not in J:
                    x,y=group[a],group[b];group=[x if t==y else t for t in group]
            if any(group[E[e][0]]==group[E[e][1]]for e in J):continue
            alone=[i for i in range(8)if group.count(group[i])==1]
            C[str((m,len(alone)))]+=1
            good=0
            for size in range(len(alone)+1):
                for V in combinations(alone,size):
                    # Unchanged support at both endpoints forces two lost and two gained links.
                    cost=sum(2 if set(E[e])&set(V)else 4 for e in J)
                    if cost<=14:
                        good+=1;D['supported_%d'%cost]+=1
                        if m:assert (cost,m,len(V)) in [(8,4,1),(14,7,2)]
            D['admissible']+=int(good>0)
    assert D['examined']==26333 and D['supported_8']==8 and D['supported_14']==16
    return dict(D),dict(C)
def boards(k):
    # Canonical reference returns slots 0..k-1. Each other world chooses an arbitrary injection in each view.
    # Fix only the first row's name order. Pack a panel into nine bits.
    choices=np.asarray(list(permutations(range(3),k)))
    n=len(choices)
    panels=(1<<(3*choices[:,None,:]+choices[None,:,:])).sum(2)
    weights=np.array([int(i).bit_count()for i in range(512)])
    delta=weights[panels^panels[0,0]]
    stats=collections.Counter()
    for start in range(0,n**8,65536):
        vectors=np.unravel_index(np.arange(start,min(n**8,start+65536)),(n,)*8)
        V=np.stack(vectors,1);V=V[(np.diff(choices[V[:,0]],axis=1)>0).all(1)]
        r=delta[V[:,:4,None],V[:,None,4:]].sum((1,2))
        stats.update(r.tolist())
        for v,d in zip(V[r<=14],r[r<=14]):
            if not d:continue
            U=choices[v];best=min([np.argwhere(U[:,ix]!=np.arange(k))for ix in permutations(range(k))],key=len)
            if d==8:assert len(best)==1
            else:assert d==14 and len(best)==2 and best[0,1]==best[1,1] and best[0,0]<4<=best[1,0]
    assert sum(stats.values())==n**8//math.factorial(k)
    assert stats[0]==1 and stats[8]==8*k*(3-k)and stats[14]==16*k*(3-k)**2
    return dict(sorted(stats.items()))
if __name__=='__main__':
    h,c=masks();d=dict(masks=h,possible=c,one=boards(1),two=boards(2))
    print(h,c,d['one'],d['two'])
    Path('Geometry.json').write_text(json.dumps(d,indent=2))

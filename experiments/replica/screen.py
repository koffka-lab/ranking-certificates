"""Post hoc. Necessary conditions for a smaller cover. Does not consult exact values at screening."""
import numpy as np,collections,json,itertools
from pathlib import Path
def match(E):
    # Each disjoint residual edge needs its own remaining endpoint.
    m={}
    def augment(x,seen):
        for a,b in E:
            if x==a and b not in seen:
                seen.add(b)
                if b not in m or augment(m[b],seen):
                    m[b]=x;return True
        return False
    return sum(augment(x,set())for x in sorted({a for a,b in E}))
def test(E,m,n,g):
    # Is g-1 impossible, feasible by required endpoints alone, or undecided?
    a,b=g-1-m,g-1-n
    while True:
        if min(a,b)<0:return 'forced'
        if not E:return 'smaller'
        left=collections.Counter(i for i,j in E)
        right=collections.Counter(j for i,j in E)
        u={i for i in left if left[i]>b}
        v={j for j in right if right[j]>a}
        if not u and not v:
            if match(E)>a+b:return 'matching'
            if len(left)<=a or len(right)<=b:return 'smaller'
            return 'open'
        a-=len(u);b-=len(v)
        E=[(i,j)for i,j in E if i not in u and j not in v]
def main():
    results={k:collections.Counter()for k in ['primary','strong']}
    def add(kind,E,m,n,g,opt):
        r=results[kind];r['all']+=1
        if not g:
            assert opt==0;r['zero']+=1;return
        r['positive']+=1
        x=test(E,m,n,g)
        if x in ['forced','matching']:assert g==opt
        elif x=='smaller':assert g>opt
        r[x]+=1
        if g>opt:r[x+'_wins']+=1
        if E:
            r['residual']+=1
            if g>opt:r['residual_wins']+=1
        if g==max(m,n):r['mark_bound']+=1
        if g>opt:r['wins']+=1
        if E and not (m or n):
            r['pure']+=1
            if g>opt:r['pure_wins']+=1
    designs=0
    for path in sorted(Path('calc').glob('*.npz')):
        with np.load(path)as z:
            for q,s in itertools.product((4,8),(4,16)):
                c=f'{q}_{s}_0'
                W=z[c+'threat']>0;C=z[c+'cost'+str(2*q-1)]
                designs+=C.shape[1]*(2*q*s+q*q*s*s)
                for j,u in np.ndindex(C.shape[:2]):
                    w=W[:,u,j];L=w[:q];R=w[q:2*q];m,n=int(L.sum()),int(R.sum())
                    E=list(zip(*np.where(w[2*q:].reshape(q,q)&~L[:,None]&~R[None,:])))
                    for k,index in [('primary',3),('strong',5)]:
                        add(k,E,m,n,int(C[j,u,index]),int(C[j,u,0]))
    d=dict(screens=results,alternatives=designs)
    print(d)
    Path('Screen.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':main()

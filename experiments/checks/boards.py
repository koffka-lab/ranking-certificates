"""Small complete-board, partial-transcript and authentication checks, independently written."""
import numpy as np, itertools as it, json, math
from pathlib import Path
def boards(q,n):
    # Names are sorted in the first left view, arbitrary injections elsewhere.
    for k in range(1,n):
        inj=list(it.permutations(range(n),k))
        for first in it.combinations(range(n),k):
            for tail in it.product(inj,repeat=2*q-1):
                x=(first,)+tail
                yield x,sum(1<<((i*q+j)*n*n+a*n+b)for i,j in it.product(range(q),repeat=2)for a,b in zip(x[i],x[q+j]))
def test(q,n,flip=False):
    D=list(boards(q,n));bits=np.array([b for x,b in D],dtype='uint64')
    labels=np.array([len(x[0])for x,b in D]);panels=[0]+list(range(1,q))+list(range(q,q*q,q))
    order=panels+[i for i in range(q*q)if i not in panels];a=n*n
    errs=[sum(1<<i for i in c)for t in range(q)for c in it.combinations(range(a*q*q),t)]
    seen=set();ambiguous=0;largest=0
    for board,truth in D:
        for error in errs:
            reply=truth^error;paid=yes=0
            counts=[];est=None
            for e in order:
                if len(counts)==2*q-1:est=sorted(counts)[q-1]
                X=set();Y=set()
                for i,j in it.product((range(n-1,-1,-1)if flip and e%2 else range(n)),repeat=2):
                    if i in X or j in Y:continue
                    b=1<<(e*a+i*n+j);paid|=b
                    if reply&b:
                        yes|=b;X.add(i);Y.add(j)
                        if est==len(X):break
                counts.append(len(X))
            assert est==len(board[0])
            if (paid,yes)in seen:continue
            seen.add((paid,yes))
            cost=np.bitwise_count((bits&paid)^yes)
            ids=np.flatnonzero(cost<q)
            S=sum(q-int(cost[j])for j in ids)
            assert all(labels[ids]==est)and len(ids)<=S<=q
            largest=max(largest,len(ids))
            if len(ids)==1:continue
            ambiguous+=1
            possible=[D[i]for i in ids];M=set()
            for (u,h),(v,k) in it.combinations(possible,2):
                # Supports localize without aligning person names.
                dif=[i for i in range(2*q)if set(u[i])!=set(v[i])]
                assert len(dif)==1 and (h^k).bit_count()==2*q
                M.update(dif)
                anchor=next(j for j in range(2*q)if j!=dif[0])
                U=[dict(zip(u[anchor],x))for x in u];V=[dict(zip(v[anchor],x))for x in v]
                assert sum(U[j][p]!=V[j][p]for j in range(2*q)for p in u[anchor])==1
                assert ((h^k)&~paid).bit_count()>=2*q-int(cost[D.index((u,h))])-int(cost[D.index((v,k))])
            assert len(M)==1
            base=possible[0][0];b=next(iter(M));j=(b+1)%(2*q)
            descriptions=[{(i,w,p)for i,x in enumerate(u)for w,p in zip(u[j],x)}for u,_ in possible]
            assert len(set.union(*descriptions)-set.intersection(*descriptions))==len(possible)
    return dict(q=q,slots=n,assignments=len(D),runs=len(D)*len(errs),unique=len(seen),ambiguous=ambiguous,largest=largest)
def distances(q):
    # Use overlap of sets of true links rather than graph edges or panel masks.
    n=3;out={};ref=np.arange(2)
    for k in [1,2]:
        choices=np.array(list(it.permutations(range(n),k)))
        start=np.array(list(it.combinations(range(n),k)))
        total=len(start)*len(choices)**(2*q-1)
        hist=np.zeros(4*q+1,dtype=int);add=0
        for first in range(0,total,40000):
            x=np.arange(first,min(total,first+40000))
            P=[]
            for b in [start]+[choices]*(2*q-1):P.append(b[x%len(b)]);x=x//len(b)
            T=np.array(P)
            for l in [1,2]:
                agree=np.zeros(T.shape[1],int)
                for name in ref[:l]:
                    hits=(T==name)
                    agree+=(hits[:q].sum(0)*hits[q:].sum(0)).sum(1)
                dist=q*q*(k+l)-2*agree
                if k==l:hist+=np.bincount(np.minimum(dist,4*q),minlength=4*q+1)
                else:
                    assert min(dist)>=q*q
                    if k==2:add+=int((dist==q*q).sum())
        tiny={i:int(v)for i,v in enumerate(hist[:4*q-1])if v}
        if q==4:
            assert tiny=={0:1,8:16,14:64//k}
            if k==2:assert add==256
        out[k]=dict(total=total,tiny=tiny,extensions=add)
    return out
def marks():
    # Four-view marks and edges. For each endpoint pair of subsets of size t,
    # every subpattern of its mask is coverable. Evaluate all masks in parallel.
    q=4;N=1<<24
    exact=np.full(N,9,np.uint8)
    for t in range(5):
        for A,B in it.product(it.combinations(range(q),t),repeat=2):
            m=sum(1<<j for j in A)+sum(16<<j for j in B)
            m+=sum(256<<(i*q+j)for i,j in it.product(range(q),repeat=2)if i in A or j in B)
            exact[m]=min(t,exact[m])
    for j in range(24):
        x=exact.reshape(-1,2,1<<j)
        np.minimum(x[:,0],x[:,1],out=x[:,0])
    # Physical single links and their unions, no view-subset optimization.
    C=np.full(N,9,np.uint8)
    panels=[(1<<i)|(16<<j)|sum(256<<(a*q+b)for a,b in it.product(range(q),repeat=2)if a==i or b==j)for i,j in it.product(range(q),repeat=2)]
    seen={0:0}
    for mask in panels:
        for g,t in list(seen.items()):seen[g|mask]=min(seen.get(g|mask,9),t+1)
    for g,t in seen.items():C[g]=t
    for j in reversed(range(24)):
        x=C.reshape(-1,2,1<<j)
        np.minimum(x[:,0],x[:,1],out=x[:,0])
    assert np.array_equal(C,exact)
    return np.bincount(C).tolist()
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    r={}
    for q,n in [(2,3),(3,2)]:
        h=test(q,n);r[str(q)]=h;print(h,flush=True)
    r["2_alternating"]=test(2,3,True);print(r["2_alternating"])
    r['distances']=distances(4);print(r['distances'])
    r['marks']=marks();print(r['marks'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(r,indent=2))

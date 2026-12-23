"""Exact positive cover, competing greedy covers, independent rectangle check."""
from functools import lru_cache
from itertools import combinations
@lru_cache(None)
def masks(q):
    n=q*q+2*q
    slots=[1<<j for j in range(2*q)]
    for e in range(q*q):
        i,j=divmod(e,q)
        slots[i]|=1<<(2*q+e);slots[q+j]|=1<<(2*q+e)
    return tuple(slots[i]|slots[q+j]for i in range(q)for j in range(q))
def bits(t):
    while t:
        h=t&-t;yield h.bit_length()-1;t^=h
def cover(q,g,path):
    for x in path:g&=~masks(q)[x]
    return not g
def parts(q,g):
    f=(1<<q)-1;L=g&f;R=(g>>q)&f
    neighbors=[(g>>(2*q+i*q))&f for i in range(q)]
    return L,R,neighbors
def allowed(q,g):
    l,r,adj=parts(q,g)
    return (g&((1<<(2*q))-1))|sum(((a&~r)<<(2*q+i*q))for i,a in enumerate(adj)if not (l>>i)&1)
@lru_cache(None)
def exact(q,g):
    l,r,N=parts(q,g)
    f=(1<<q)-1;best=q+1
    # Only try supersets of required left views, add the necessary right endpoints.
    maybe=sum((1<<i)for i in range(q) if N[i]&~r)&~l
    sub=0
    while True:
        a=l|sub;b=r
        if a.bit_count()<best:
            for i in bits(maybe&~sub):b|=N[i]
            size=max(a.bit_count(),b.bit_count())
            if size<best:
                best=size;out=(a,b)
                if best==max(l.bit_count(),r.bit_count()):break
        if sub==maybe:break
        sub=(sub-maybe)&maybe
    a,b=out
    A=list(bits(a));B=list(bits(b));A.extend([0]*(best-len(A)));B.extend([0]*(best-len(B)))
    sol=tuple(i*q+j for i,j in zip(A,B))
    assert len(set(sol))==len(sol) and cover(q,g,sol)
    return sol
@lru_cache(None)
def complement(q,g):
    L,R,E=parts(q,g)
    # Independent dual. Try the largest unselected right subset first and retain every safe left view.
    free=[j for j in range(q)if not R>>j&1]
    for t in range(min(q-L.bit_count(),len(free)),-1,-1):
        for chosen in combinations(free,t):
            y=sum(1<<z for z in chosen)
            x=[i for i in range(q)if not (L>>i)&1 and not (E[i]&y)]
            if len(x)>=t:return q-t,tuple(x[:t]),chosen
def bestlinks(q,g,w):
    M=masks(q)
    if w is None:scores=[(d&g).bit_count()for d in M]
    else:
        a=[0]*(2*q);x=[0]*(q*q)
        for h in bits(g):
            if h<2*q:a[h]=w[h]
            else:
                e=h-2*q;i,j=divmod(e,q)
                x[e]=w[h];a[i]+=w[h];a[q+j]+=w[h]
        scores=[a[i]+a[q+j]-x[q*i+j]for i in range(q)for j in range(q)]
    v=max(scores);assert v>0
    return tuple(i for i,m in enumerate(scores)if m==v)
def trim(q,g,path):
    z=list(path)
    for a in reversed(path):
        t=[x for x in z if x!=a]
        if cover(q,g,t):z=t
    return tuple(z)
def greedy(q,g,w=None,reverse=False):
    initial=g;path=[];M=masks(q)
    while g:
        choices=bestlinks(q,g,w)
        h=choices[-1]if reverse else choices[0]
        path.append(h);g&=~M[h]
    return trim(q,initial,path)
@lru_cache(None)
def plain(q,g,reverse):
    return greedy(q,g,None,reverse)
def anytie(q,g,w,target):
    # A hit proves the primary loss can be repaired by legal greedy ties. A miss means all ordered paths exhausted.
    M=masks(q);nodes=0
    @lru_cache(None)
    def choices(a):
        return bestlinks(q,a,w)
    def visit(a,path):
        nonlocal nodes
        nodes+=1
        if not a:
            if len(trim(q,g,path))==target:return path
            return None
        cand=choices(a)
        # Explore coverage-preserving candidates before the others. Search all children on a negative result.
        for h in sorted(cand,key=lambda k:len(exact(q,a&~M[k]))):
            child=visit(a&~M[h],path+(h,))
            if child is not None:return child
        return None
    answer=visit(g,())
    return answer,nodes
def evaluate(q,w):
    g=sum(1<<i for i,x in enumerate(w)if x)
    if not g:return (0,)*7,None
    reduced=allowed(q,g)
    z=exact(q,reduced);t=len(z)
    assert cover(q,g,z)
    a=plain(q,g,False);b=greedy(q,g,w)
    p=min(len(a),len(b))
    assert min(len(a),len(b))>=t and all(cover(q,g,x)for x in [a,b])
    if p==t:return (t,len(a),len(b),p,p,p,p),None
    paths=[a,b,plain(q,g,True),greedy(q,g,w,True)]
    for r in [False,True]:
        paths.extend([plain(q,reduced,r),greedy(q,reduced,w,r)])
    assert all(cover(q,g,x)and len(x)>=t for x in paths)
    y=min(map(len,paths[:4]));s=min(map(len,paths))
    assert complement(q,g)[0]==t
    proof=dict(weights=w,exact=z,paths=paths,rectangle=complement(q,g))
    if y>t:
        trials=[];can=False
        for ww in (None,w):
            path,n=anytie(q,g,ww,t);trials.append([path,n])
            if path is not None:can=True;break
        proof['greedy_paths']=trials
    else:can=True
    robust=s
    if s>t and can:robust=t
    elif s>t:
        for ww in (None,w):
            path,n=anytie(q,reduced,ww,t);proof.setdefault('reduced_paths',[]).append([path,n])
            if path is not None:robust=t;break
    # Last two counts represent positions where no optimal tie path exists, not optimal greedy cost.
    return (t,len(a),len(b),p,y,s,t+int(robust>t)),proof


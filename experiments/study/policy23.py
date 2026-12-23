"""Implement the printed bound and its attaining policy. No game-tree optimizer used."""
import itertools,functools
def labels(seq):
    keys={}
    return tuple(keys.setdefault(v,len(keys))for v in seq)
def surplus(s,G):
    v=[s[i]for i in G]
    return sum(v)-max(v)
def formula(s,u,g,p,old=False):
    groups=[tuple(i for i,k in enumerate(g)if k==j)for j in sorted(set(g))]
    P=next(t for t in groups if p in t)
    Q=[i for i in range(len(s))if i not in P]
    if not Q:return 0,None,0,None
    G=max(groups,key=lambda J:surplus(s,J));R=surplus(s,G)
    h=min(max(s[j]for j in Q),max(0,u[p]-s[p]+1))
    w=[max(0,x-h)for x in s];w[p]=s[p]if old else 1
    d=sum(min(s[i],h)for i in range(len(s))if i!=p)-h
    rp=surplus(s,P);gain=min(R,max(rp,d+surplus(w,P)))
    return sum(s)-1-gain,(P if rp>=gain else G),h,P
def adaptive(s,u,y,g):
    if len(set(g))<2:return 0,None
    cand=[i for i,b in enumerate(y)if b==max(y)]
    sols=[formula(s,u,g,p)for p in cand]
    assert len({a for a,G,h,P in sols})==1
    a,G,h,P=sols[0]
    return a,(cand[0],G,h,P)
def fixed(s,u,g):
    if len(set(g))<2:return (0,)*len(s)
    plans=[]
    for k in sorted(set(g)):
        for m in range(1,max(t for i,t in enumerate(s)if g[i]==k)+1):
            z=tuple(max(0,b-m)if g[i]==k else b+m-1 for i,b in enumerate(s))
            if all(a<=b for a,b in zip(z,u)):plans.append(z)
    return min(plans,key=lambda z:(sum(z),z))
def evaluate(s,u,y,g):
    if len(set(g))<2:return 0,0,0
    a,_=adaptive(s,u,y,g)
    return a,sum(fixed(s,u,g)),max(formula(s,u,g,i,True)[0] for i in range(len(s)))
def step(weights,idx,bit):return tuple(max(0,t-int((i==idx)!=bit))for i,t in enumerate(weights))
def conflict(r,g):return len({v for x,v in zip(r,g)if x})>1
def next_slot(r,g,avail,spec,yes):
    p,G,h,P=spec
    if G!=P and r[p]>0 and yes<h:return p
    J=P if (r[p] or yes>=h) else G
    protect=sum(r[k]>0 for k in J)>1
    return min((cells[0],j)for j,cells in enumerate(avail)if r[j]and cells and (not protect or j not in J))[1]
def act(s,u,y,g,available,B,fixed_order=False):
    a,plan=adaptive(s,u,y,g)
    if not a:return [],0
    lists=[list(t)for t in available]
    z=fixed(s,u,g)
    sequence=[(coord,j)for j,t in enumerate(z)for coord in lists[j][:t]]
    seq=[];r=s;yes=0
    while conflict(r,g):
        if fixed_order:coord,j=sequence[len(seq)]
        else:
            j=next_slot(r,g,lists,plan,yes);coord=lists[j].pop(0)
        bit=int(B.ask(coord));yes+=int(j==plan[0]and bit)
        r=step(r,j,bit);seq.append((*coord,bit))
        assert any(r)
    assert len(seq)<=(sum(z)if fixed_order else a)
    return seq,next(i for i,t in enumerate(r)if t)

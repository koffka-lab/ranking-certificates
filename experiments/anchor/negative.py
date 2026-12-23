"""Explicit upper and lower certificates with all old positives authenticated."""
import numpy as np
from itertools import product
def endpoints(P,H,S):
    s=S.shape[1]
    harm=[set(),set()]
    for e in range(16):
        i,j=e//4,4+e%4
        for d in range(2):
            x,y=(i,j)if not d else(j,i)
            h=H[2*e+d]
            score=P[e,d][:,S[x]][:,:,None]==S[y]
            if d:score=score.transpose(0,2,1)
            totals=h[:,None,None]+score
            a,b=np.triu_indices(7,1)
            order=np.any(np.sign(totals[a]-totals[b])!=np.sign(h[a]-h[b])[:,None,None],axis=0)
            lead=np.any((totals==totals.max(0))!=(h==h.max())[:,None,None],axis=0)
            for r,mask in enumerate([order,lead]):
                for p,q in zip(*np.nonzero(mask)):harm[r].add((e,int(p),int(q)))
    return [sorted(v)for v in harm]
def pack(harm,s):
    if not harm:return []
    best=[]
    for attempt in range(12):
        rng=np.random.default_rng(83300+attempt)
        hits=np.zeros((16,s,s),bool)
        for x in harm:hits[x]=True
        taken=np.zeros_like(hits)
        final=[]
        for idx in rng.permutation(len(harm)):
            e,u,v=harm[idx]
            if taken[e,u,v]:continue
            # Draw a batch, keeping the tuple with the fewest other harmful links.
            row=rng.integers(s,size=(512,8));row[:,e//4]=u;row[:,e%4+4]=v
            left=row[:,:4].repeat(4,axis=1);right=np.tile(row[:,4:],(1,4))
            coords=(np.arange(16),left,right)
            costs=hits[coords].sum(axis=1)+100*taken[coords].any(axis=1)
            m=costs.argmin()
            if costs[m]>=100:continue
            taken[np.arange(16),left[m],right[m]]=True
            final.append(row[m].tolist())
        if len(final)>len(best):best=final
        if len(best)==min(len(harm),s*s):break
    return best
def evaluate(P,H,S):
    bad=endpoints(P,H,S);s=S.shape[1]
    records=[]
    # Independently sort the tied score groups for a cell in each affected direction.
    def weak(h):
        return tuple(tuple(np.flatnonzero(h==t))for t in sorted(set(h),reverse=True))
    old=[weak(h)for h in H]
    # A local alternative can be extended by arbitrary spare slots everywhere else.
    check=[set(),set()]
    for e,u,v in product(range(16),range(s),range(s)):
        x=S[e//4,u];y=S[e%4+4,v]
        for d in (0,1):
            h=2*e+d
            a,b=(x,y)if d==0 else (y,x)
            new=weak(H[h]+(P[e,d,:,a]==b))
            if new!=old[h]:check[0].add((e,u,v))
            if new[0]!=old[h][0]:check[1].add((e,u,v))
    for t,items in enumerate(bad):
        assert set(items)==check[t]
        certificates=pack(items,s);used=set()
        for v in certificates:
            links={(e,v[e//4],v[4+e%4])for e in range(16)}
            assert len(links)==16 and used.isdisjoint(links) and links&check[t]
            used.update(links)
        upper=min(len(items),s*s);lower=len(certificates)
        assert lower<=upper
        records.append(dict(negative_links=items,pack=certificates,upper=upper,lower=lower))
    return records

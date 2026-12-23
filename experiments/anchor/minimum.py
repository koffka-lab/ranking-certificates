"""Positive-only minimization. Compare a view cover with an independent hitting-set search."""
from functools import lru_cache
from collections import defaultdict
import itertools, numpy as np
@lru_cache(None)
def cover(mark,pairs):
    # Formula being tested. L and R are endpoint masks, low bit first.
    best=5
    for left in range(16):
        if mark&15&~left: continue
        right=mark>>4
        for a in range(4):
            if not left>>a&1:right|=(pairs>>(a*4))&15
        cost=max(left.bit_count(),right.bit_count())
        if cost<best:
            L=[i for i in range(4) if left>>i&1];R=[i for i in range(4)if right>>i&1]
            proposal=tuple(4*i+j for i,j in itertools.zip_longest(L,R,fillvalue=0));best=cost
    return proposal
@lru_cache(None)
def traverse(current):
    # Rows are positive cells lost by concrete assignments. No view or person labels.
    if not current:return ()
    smallest=min(current,key=int.bit_count)
    best=None
    while smallest:
        j=smallest&-smallest;smallest^=j
        rem=tuple(c for c in current if not j&c)
        value=(j.bit_length()-1,)+traverse(rem)
        if best is None or len(value)<len(best):best=value
    return best
def hitset(conflicts):
    # Connected components of a set system on opaque positive-cell IDs.
    bycell=defaultdict(set)
    for h,group in enumerate(conflicts):
        for cell in group:bycell[cell].add(h)
    rest=set(range(len(conflicts)));result=[]
    while rest:
        seen=set();component=set();stack=[rest.pop()]
        while stack:
            j=stack.pop();component.add(j)
            for x in conflicts[j]:
                if x in seen:continue
                seen.add(x);overlap=bycell[x]&rest;rest.difference_update(overlap);stack.extend(overlap)
        keys=sorted(seen);ids={x:1<<j for j,x in enumerate(keys)}
        rows=tuple(sorted(set(sum(ids[x]for x in conflicts[h])for h in component)))
        answer=traverse(rows)
        result.extend(keys[a]for a in answer)
    return set(result)
def facts(U,n):
    # Canonical positive identifiers are panel and pair of observed slot numbers.
    return np.array([(e*n+U[e//4].astype('i8'))*n+U[4+e%4] for e in range(16)]).T
def deleted(U,S):
    # Rebuild the reference positives lost by each movement family from actual slot pairs.
    n=U.shape[1]+S.shape[1];base=facts(U,n);loss=[]
    for f,roles in enumerate([(i,) for i in range(8)]+list(itertools.product(range(4),range(4,8)))):
        for v in roles:
            assert len(np.unique(np.r_[U[v],S[v]]))==n
        Z=U.copy()
        for v in roles:Z[v]=S[v,0]
        # Evaluate each column separately as a rival, never move all people at once.
        after=facts(Z,n);discard=after!=base
        assert (discard.sum(1)==(4 if f<8 else 7)).all()
        assert not np.isin(after[discard],base).any()
        loss.append(base[discard].reshape(len(base),-1))
    return base,loss
def irreducible(rows,chosen):
    critical=set()
    for row in rows:
        used=chosen.intersection(row)
        assert used
        if len(used)==1:critical.update(used)
    assert chosen==critical
def audit(U,S,A,B):
    k=U.shape[1];base,loss=deleted(U,S)
    # A rival is excluded if and only if some lost positive is authenticated.
    flags=np.concatenate([np.bitwise_or.reduce(a,axis=2) for a in (A,B)])
    evidence={};results=[];irreducible_count=0
    for b,stop in ((4,8),(7,24)):
        counts=[]
        for t in range(6):
            events=(flags[:stop]>>t)&1
            marks=np.arange(stop,dtype='i8')
            key=(1<<marks)@events.astype('i8')
            proposal={}
            for p,v in enumerate(key.tolist()):
                links=cover(v&255,v>>8)
                if links:proposal[p]=list(links)
            chosen={int(base[p,h]) for p,J in proposal.items()for h in J}
            # Separately solve a global hitting set on the actual cells, retaining duplicate people.
            conflicts=[loss[m][i].tolist()for m,i in zip(*np.nonzero(events))]
            optimal=hitset(conflicts)
            assert len(optimal)==len(chosen)
            irreducible(conflicts,chosen);irreducible(conflicts,optimal)
            irreducible_count+=len(chosen)
            evidence[str(b)+'_'+str(t)]=dict(cover=proposal,exact_cells=sorted(optimal))
            counts.append(len(chosen))
        results.append(counts)
    return results,evidence,irreducible_count


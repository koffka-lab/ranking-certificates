"""Additive failure when all reference positives are authenticated and overlap is unknown."""
from functools import lru_cache
from itertools import combinations,product
import numpy as np
@lru_cache(None)
def grid(s):
    return np.indices((s,)*4,dtype='i2').reshape(4,-1)
def maximize(A):
    # Left conditioned max-sum. A[i,j,u,v] is an integer margin shift.
    s=A.shape[2];q=grid(s)
    values=np.zeros(q.shape[1],'i2');positions=[]
    for j in range(4):
        Z=sum(A[i,j][q[i]]for i in range(4))
        positions.append(Z.argmax(1))
        values+=Z.max(1)
    h=int(np.argmax(values));return int(values[h]),q[:,h].tolist()+[int(t[h])for t in positions]
def bound_max(A):
    # Independent right-first search. Bound a prefix by letting each left feature
    # choose an independent remaining right coordinate on each unfinished panel.
    s=A.shape[2]
    upper=np.zeros((5,4,s),'i2')
    for j in range(3,-1,-1):upper[j]=upper[j+1]+A[:,j].max(axis=2)
    def recurse(depth,V,best):
        if depth==4:return max(best,int(V.max(1).sum()))
        vals=V[:,:,None]+A[:,depth]
        bounds=(vals+upper[depth+1,:,:,None]).max(1).sum(0)
        for m in np.argsort(-bounds):
            if bounds[m]<=best:break
            best=recurse(depth+1,vals[:,:,m],best)
        return best
    return recurse(0,np.zeros((4,s),'i2'),-33)
def additions(H,S,P):
    # Each side has unlinked spares. Choosing one in every view adds 16 ones while losing none.
    s=S.shape[1];assert s>=2
    T=np.empty((4,4,2,7,s,s),'i1')
    changes=[False]*3
    for e in range(16):
        i,j=divmod(e,4)
        L=S[i];R=S[4+j]
        T[i,j,0]=P[e,0][:,L,None]==R
        T[i,j,1]=P[e,1][:,R,None].transpose(0,2,1)==L[:,None]
        for d in range(2):
            h=H[2*e+d];y=h+T[i,j,d].reshape(7,-1).T
            for a,b in combinations(range(7),2):
                av=np.sign(h[a]-h[b]);bv=np.sign(y[:,a]-y[:,b])
                if (av!=bv).any():changes[0]=True
                if (av*bv<0).any():changes[1]=True
            if ((y==y.max(1,keepdims=True))!=(h==h.max())).any():changes[2]=True
    assert not changes[1]
    M=T.sum(axis=2,dtype='i1');G=H.sum(0)
    intervals={};failure=[False]*3;witness={}
    for a,b in combinations(range(7),2):
        dx=M[:,:,a]-M[:,:,b];ext=[]
        for sign in [-1,1]:
            t=sign*dx
            value,idx=maximize(t)
            assert bound_max(t)==value
            Y=G.copy()
            for i,j in product(range(4),repeat=2):
                e=4*i+j;l=S[i,idx[i]];r=S[4+j,idx[4+j]]
                Y+=(P[e,0,:,l]==r).astype('i4')+(P[e,1,:,r]==l).astype('i4')
            change=int(Y[a]-Y[b]);ext.append(change)
            assert change==G[a]-G[b]+sign*value
            # Check all events on the explicit witness. A failure of any endpoint is a pairwise inequality.
            A,B=np.triu_indices(7,1);old=np.sign(G[A]-G[B]);new=np.sign(Y[A]-Y[B])
            flags=[bool((old!=new).any()),bool((old*new<0).any()),bool(((G==G.max())!=(Y==Y.max())).any())]
            for j,flag in enumerate(flags):
                if flag:
                    failure[j]=True
                    if j not in witness:witness[j]=dict(spare_indices=idx,hits=Y.tolist())
        intervals[str(a)+'-'+str(b)]=ext
    return dict(panel=changes,pooled=failure,ranges=intervals,examples=witness)
def exhaustive():
    # For three tiny examples compare every one of the 2^8 or 3^8 allocations to both solvers.
    rng=np.random.default_rng(452634);tot=0
    for s in (2,3):
        for _ in range(5):
            a=rng.integers(-2,3,(4,4,s,s),dtype='i1')
            U=np.indices((s,)*8).reshape(8,-1)
            v=sum(a[i,j,U[i],U[4+j]] for i,j in product(range(4),repeat=2))
            assert maximize(a)[0]==bound_max(a)==int(v.max())
            tot+=len(v)
    return tot
if __name__=='__main__':print('PASS small maxima',exhaustive())

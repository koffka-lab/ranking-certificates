"""Classify an entire one-person move family by hit differences on incident directed panels."""
import numpy as np
def signs(H,D):
    # D[panel,...,method], broadcasting the hit reference
    R=H.reshape((len(H),)+(1,)*(D.ndim-2)+(7,))
    Y=D+R
    change=np.zeros(Y.shape[:-1],bool);invert=change.copy()
    for i in range(7):
        for j in range(i):
            a=R[...,i]-R[...,j];b=Y[...,i]-Y[...,j]
            change|=np.sign(a)!=np.sign(b)
            invert|=a*b<0
    leader=((Y==Y.max(-1,keepdims=True))!=(R==R.max(-1,keepdims=True))).any(-1)
    return np.stack((change,invert,leader),-1)
def classify(U,P):
    q=len(U)//2;n=P.shape[-1];k=U.shape[1];s=n-k;r=q*q
    S=np.array([np.setdiff1d(np.arange(n),x)for x in U])
    i,j=np.divmod(np.arange(r),q);j+=q
    assert P.shape==(2*r,7,n)and S.shape==(2*q,s)
    R=P[::2].transpose(0,2,1);T=P[1::2].transpose(0,2,1)
    V=np.arange(r)[:,None]
    x=U[i];y=U[j];x1=S[i];y1=S[j]
    F=R[V,x];G=T[V,y];FL=R[V,x1];GR=T[V,y1]
    old=np.stack([F==y[...,None],G==x[...,None]],1).astype('i2')
    H=old.sum(2,dtype='i4');base=H.sum((0,1),dtype='i4')
    left=np.stack([FL[:,None,:,:]==y[:,:,None,None],G[:,:,None,:]==x1[:,None,:,None]],1).astype('i2')-old[:,:,:,None,:]
    right=np.stack([F[:,:,None,:]==y1[:,None,:,None],GR[:,None,:,:]==x[:,:,None,None]],1).astype('i2')-old[:,:,:,None,:]
    both=np.stack([FL[:,:,None,:]==y1[:,None,:,None],GR[:,None,:,:]==x1[:,:,None,None]],1).astype('i2')
    def panel(Q):
        Z=signs(H.reshape(-1,7),Q.reshape((-1,)+Q.shape[2:]))
        return Z.reshape(r,2,*Z.shape[1:]).any(1).astype('i2')
    L=panel(left);M=panel(right)
    def grouped(A,axis):return A.reshape(q,q,*A.shape[1:]).sum(axis,dtype='i2')
    LA,RA=grouped(L,1),grouped(M,0)
    LAH,RAH=left.sum(1,dtype='i2'),right.sum(1,dtype='i2')
    LH,RH=grouped(LAH,1),grouped(RAH,0)
    blocks=np.concatenate([LA,RA])>0
    deltas=np.concatenate([LH,RH])
    single=np.concatenate((blocks,signs(base[None,:],deltas)),axis=-1)
    cgroups=[single.sum(axis=2,dtype='i2')]
    examples={}
    # Compute double costs in blocks to bound memory at all supported widths.
    for l in range(0,r,12):
        a=slice(l,min(l+12,r))
        added=both[a,:,None,:,:,:]-old[a,:,:,None,None,:]
        shape=added.shape
        new=signs(H[a].reshape(-1,7),added.reshape((-1,)+shape[2:])).reshape(*shape[:-1],3).any(1)
        new|=(LA[i[a]]-L[a])[:,:,:,None,:]>0
        new|=(RA[j[a]-q]-M[a])[:,:,None,:,:]>0
        pooled=added.sum(1,dtype='i2')
        pooled+=(LH[i[a]]-LAH[a])[:,:,:,None,:]
        pooled+=(RH[j[a]-q]-RAH[a])[:,:,None,:,:]
        double=np.concatenate((new,signs(base[None,:],pooled)),axis=-1)
        cgroups.append(double.sum(axis=(2,3),dtype='i2'))
    return H.reshape(-1,7),np.concatenate(cgroups)
def independently(U,P,u,full=True):
    # Place the same person in each allowable configuration, and rescore by direct nominations.
    # No reuse of the primary panel masks or hit deltas.
    q=len(U)//2;k=U.shape[1];n=P.shape[-1]
    S=[sorted(set(range(n))-set(x))for x in U];s=n-k
    v=U[:,u];grids=[v[:,None]];size=2*q+q*q
    for t in range(2*q):
        z=np.tile(v[:,None],s);z[t]=S[t];grids.append(z)
    for i in range(q):
        for j in range(q,2*q):
            z=np.tile(v[:,None],s*s);z[i]=np.repeat(S[i],s);z[j]=np.tile(S[j],s);grids.append(z)
    tests=np.hstack(grids);N=tests.shape[1]
    def cmp(h):
        seq=np.argsort(h[0],kind='stable');y=h[:,seq].T;z=y[:,0];sep=z[1:]!=z[:-1]
        weak=np.where(sep[:,None],y[1:]<=y[:-1],y[1:]!=y[:-1]).any(0)
        reverse=np.zeros(N,bool)
        for j in np.flatnonzero(sep):
            reverse|=np.maximum.reduce(y[:j+1])>np.minimum.reduce(y[j+1:])
        lead=((y==y.max(0))!=(z==z[-1])[:,None]).any(0)
        return np.array([weak,reverse,lead]).T
    pooled=np.zeros((N,7),'i4');output=np.zeros((N,3),bool);original=[]
    for h,Q in enumerate(P):
        i,j=divmod(h//2,q);j+=q
        if h%2:i,j=j,i
        stay=np.arange(k)!=u
        fixed=(Q[:,U[i,stay]]==U[j,stay]).sum(1)
        totals=fixed+(Q[:,tests[i]].T==tests[j,:,None])
        original.append(totals[0]);pooled+=totals;output|=cmp(totals)
    flags=np.c_[output,cmp(pooled)]
    assert not flags[0].any()
    values=np.array([a.sum(0)for a in np.split(flags,np.cumsum([1]+[s]*(2*q)+[s*s]*(q*q-1)))[1:]])
    return np.array(original),values,flags,tests


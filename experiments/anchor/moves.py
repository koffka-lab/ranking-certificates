"""First calculation. Classify each change by its per-panel seven-bit nomination outcomes."""
import itertools, numpy as np
from functools import lru_cache
def diff(h,Y):
    # Y is 7 by number of possible assignments. Return three-bit masks.
    change=np.zeros(Y.shape[1],bool);reverse=change.copy()
    for i,j in itertools.combinations(range(7),2):
        if h[i]==h[j]:change|=Y[i]!=Y[j]
        else:
            if h[i]<h[j]:i,j=j,i
            change|=Y[i]<=Y[j];reverse|=Y[i]<Y[j]
    lead=np.any((Y==Y.max(0))!=(h==h.max())[:,None],0)
    return change.astype('u1')+2*reverse.astype('u1')+4*lead.astype('u1')
def symbols(H):
    shifts=np.arange(7);bits=((np.arange(128)[None,:]>>shifts[:,None])&1).astype('i2')
    delta=bits[:,None,:]-bits[:,:,None]
    codes=np.array([diff(v,v[:,None]+delta.reshape(7,-1)).reshape(128,128)for v in H])
    return bits,codes
def primary(U,P,S):
    k=U.shape[1];s=S.shape[1];m=32
    # Store a bit pattern per link, one bit per rule.
    R=P.reshape(m,7,-1);A=np.zeros((m,k),'u1');B=np.zeros((8,m,k,s),'u1');C=np.zeros((m,s,s),'u1')
    for h in range(m):
        i,j=divmod(h//2,4);j+=4
        if h%2:i,j=j,i
        def word(x,y):
            w=R[h][:,x]==y
            return np.packbits(w,axis=0,bitorder='little')[0]
        A[h]=word(U[i],U[j])
        B[i,h]=word(S[i][None,:],U[j][:,None])
        B[j,h]=word(U[i][:,None],S[j][None,:])
        a=word(S[i][:,None],S[j][None,:])
        C[h]=a.T if h%2 else a
    flag=lambda h,r:lookup[h,A[h,:,None],B[r,h]]
    hit=lambda h,r:bits[:,B[r,h]]-bits[:,A[h]][:,:,None]
    decode=np.array([np.unpackbits(np.array([a],'u1'),bitorder='little')[:7]for a in range(128)],'i4')
    H=decode[A].sum(1);G=H.sum(0)
    bits,lookup=symbols(H)
    # Omit the common panel of the two moved views before combining independent deltas.
    def incidence(v):
        return [h for h in range(32)if v in (h//8,4+(h//2)%4)]
    def subtotal(r,skip):
        idx=[h for h in incidence(r)if h//2!=skip]
        return np.bitwise_or.reduce([flag(h,r)for h in idx]),sum(hit(h,r)for h in idx)
    def pack(F,D):
        out=F.ravel() + 8*diff(G,G[:,None]+D.reshape(7,-1))
        return out.reshape(k,-1)
    singles=[];pairs=[]
    for v in range(8): singles.append(pack(*subtotal(v,-1)))
    for i,j in itertools.product(range(4),range(4)):
        e=4*i+j;l,x=subtotal(i,e);r,y=subtotal(j+4,e)
        D=x[:,:,:,None]+y[:,:,None,:];F=l[:,:,None]|r[:,None,:]
        for h in (2*e,2*e+1):
            D+=bits[:,C[h]][:,None,:,:]-bits[:,A[h]][:,:,None,None]
            F|=lookup[h,A[h,:,None,None],C[h][None,:,:]]
        pairs.append(pack(F,D))
    return H,np.stack(singles),np.stack(pairs)
def direct(U,P,S,ref,A,B):
    # Recompute in a different coordinate system. Group reference hits by tied rank.
    n=P.shape[-1];k=U.shape[1];s=S.shape[1]
    V=P.reshape(32,7,n).transpose(0,2,1).copy()
    def status(h,Z):
        order=np.argsort(h);values=h[order];z=Z[:,order].T
        gaps=values[1:]>values[:-1];delta=z[1:]-z[:-1]
        change=np.where(gaps[:,None],delta<=0,delta!=0).any(0)
        strict=np.zeros(len(Z),bool)
        for t in np.flatnonzero(gaps):
            strict|=z[:t+1].max(0)>z[t+1:].min(0)
        lead=((z==z.max(0))!=(values==values[-1])[:,None]).any(0)
        return np.array([change,strict,lead],'u1')
    def panel(a,b):return 2*(4*min(a,b)+max(a,b)-4)+(a>b)
    triples=[(a,b,panel(a,b))for a in range(8)for b in range(8)if (a<4)!=(b<4)]
    fixed=[];table={}
    for a,b,h in triples:
        personal=V[h,U[a]]==U[b,:,None]
        totals=personal.sum(0).astype('i4')
        assert np.array_equal(totals,ref[h])
        remain=totals[None,:]-personal
        fixed.append((a,b,h,remain,totals))
        # Cache classification of all possible changes in a directed hit vector.
        D=(np.indices((3,)*7).reshape(7,-1).T-1).astype('i4')
        table[h]=np.array([1,2,4],'u1')@status(totals,totals+D)
    pooled=ref.sum(0)
    powers=(3**np.arange(6,-1,-1)).astype('i4')
    expected=[(a,)for a in range(8)]+list(itertools.product(range(4),range(4,8)))
    for pair in expected:
        target=A[pair[0]]if len(pair)==1 else B[4*pair[0]+pair[1]-4]
        for start in range(0,k,128):
            stop=min(k,start+128)
            grid=np.indices((stop-start,)+(s,)*len(pair)).reshape(1+len(pair),-1)
            owner=start+grid[0];positions=U[:,owner].copy()
            for v,slot in zip(pair,grid[1:]):positions[v]=S[v,slot]
            row=np.zeros(len(owner),'u1');out=np.zeros((len(owner),7),'i4')
            for a,b,h,remain,totals in fixed:
                if a in pair or b in pair:
                    values=remain[owner]+(V[h,positions[a]]==positions[b,:,None])
                    key=(values+1-totals)@powers
                    row|=table[h][key];out+=values
                else:out+=totals
            result=row+np.array([8,16,32],'u1')@status(pooled,out)
            assert np.array_equal(result,target[start:stop].ravel()),(pair,start,stop)
    return A.size+B.size


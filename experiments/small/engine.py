"""Count-blind acquisition and reconstruction by full rows and columns of panels.
Inputs to this module are priorities, nominations and a callback for paid answers."""
import itertools,numpy as np
def prepare(R,q):
    N=[];P=[]
    for i,j in itertools.product(range(q),repeat=2):
        X,Y=[R[f'{i}{j}{d}']for d in range(2)]
        N.append((X.argmin(-1),Y.argmin(-1)))
        P.append(np.argsort((X.sum(0)+Y.sum(0).T).ravel(),kind='stable').tolist())
    return N,P
class Paid:
    def __init__(self,A):
        self.__A=A
        self.X=np.full(A.shape,-1,'i1')
    def ask(self,z):
        if self.X[z]<0:self.X[z]=self.__A[z]
        return self.X[z]
    def dense(self):self.X[:]=self.__A
def collect(B,q,P,k=None):
    n=B.X.shape[2]
    cross=list(range(q))+list(range(q,q*q,q))
    order=cross+[i for i in range(q*q) if i not in cross]
    matches={};counts=[]
    for e in order:
        hints=[]
        if e not in cross:
            A=matches[(e//q)*q];back={v:u for u,v in matches[0].items()};C=matches[e%q]
            if len(A)==len(back)==len(C)==k and all(v in back and back[v]in C for v in A.values()):
                hints=[n*u+C[back[v]]for u,v in sorted(A.items())]
        L={};taken=set()
        for z in itertools.chain(hints,P[e]):
            u,v=divmod(z,n)
            if u in L or v in taken:continue
            if B.ask((e,u,v)):
                L[u]=v;taken.add(v)
                if len(L)==k:break
        counts.append(len(L));matches[e]=L
        if len(counts)==2*q-1 and k is None:k=sorted(counts)[q-1]
    return k,counts
def crosses(X,q,k):
    pos=X==1
    valid={};back={}
    for e in range(q*q):
        u,v=np.where(pos[e])
        if len(u)==k==len(set(u))==len(set(v)):
            valid[e]=dict(zip(u.tolist(),v.tolist()));back[e]=dict(zip(v.tolist(),u.tolist()))
    results={};total=int(pos.sum())
    for i,j in itertools.product(range(q),repeat=2):
        if any(i*q+x not in valid or x*q+j not in valid for x in range(q)):continue
        # The matchings on the cross determine tokens at every view.
        anchor=valid[i*q+j]
        U=list(anchor);V=list(anchor.values())
        if any(anchor.keys()!=valid[i*q+x].keys()or back[i*q+j].keys()!=back[x*q+j].keys() for x in range(q)):continue
        L=[[back[x*q+j][v]for v in V]for x in range(q)]
        R=[[valid[i*q+y][u]for u in U]for y in range(q)]
        slots=np.asarray(L+R,'u1')
        slots=slots[:,np.argsort(slots[0])]
        key=slots.tobytes()
        if key in results:continue
        labels=X[np.arange(q*q).reshape(q,q,1),slots[:q,None,:],slots[None,q:,:]]
        c=total+int((labels==0).sum())-int((labels==1).sum())
        if c<q:results[key]=c
    assert results
    return results
def maps(key,q):
    V=np.frombuffer(key,dtype='u1').reshape(2*q,-1)
    return tuple(tuple(sorted(zip(x.tolist(),y.tolist())))for x in V[:q]for y in V[q:])
def labels(key,q,C):
    X=np.frombuffer(key,dtype='u1').reshape(2*q,-1)
    i,j=np.triu_indices(5,1)
    U=np.repeat(X[:q],q,axis=0);V=np.tile(X[q:],(q,1))
    def hits(x,y,d):
        a=np.stack([r[d]for r in C])
        return (np.take_along_axis(a,x[:,None,:],axis=-1)==y[:,None,:]).sum(2)
    H=np.stack([hits(U,V,0),hits(V,U,1)],axis=1)
    return np.sign(H[:,:,i]-H[:,:,j]).astype('i1').tobytes()
def classify(W,C,q):
    return {key:labels(key,q,C) for key in W}
def possibilities(W,F):
    return len(set(F[x]for x in W))
def update(W,z,bit,T,q):
    for h in list(W):
        W[h]+=int((z in T[h])!=bool(bit))
        if W[h]>=q:del W[h]
    assert W
def sets(W,q):
    return {h:{(e,u,v)for e,m in enumerate(maps(h,q))for u,v in m}for h in W}
def adaptive(B,W,F,q):
    R=dict(W);steps=[]
    if possibilities(R,F)>1:
        T=sets(R,q)
        while possibilities(R,F)>1:
            D={}
            for x,y in itertools.combinations(R,2):
                if F[x]!=F[y]:
                    for z in T[x]^T[y]:
                        if B.X[z]<0:D[z]=D.get(z,0)+1
            z=min(D,key=lambda v:(-D[v],v));bit=int(B.ask(z))
            steps.append((*z,bit));update(R,z,bit,T,q)
    return next(iter(F[x]for x in R)),steps,len(R)
def fixed_plan(caps,res,class_ids):
    conflicts=[(i,j)for i,j in itertools.combinations(range(len(res)),2)if class_ids[i]!=class_ids[j]]
    if not conflicts:return (0,)*len(res)
    valid=(z for z in itertools.product(*(range(c+1)for c in caps)) if all(z[i]+z[j]>res[i]+res[j]for i,j in conflicts))
    return min(valid,key=lambda z:(sum(z),z))
def batch(B,W,F,q):
    R=dict(W);steps=[]
    if possibilities(W,F)>1:
        T=sets(W,q);common=set.intersection(*T.values())
        options=[sorted(z for z in T[h]-common if B.X[z]<0)for h in W]
        assert sum(map(len,options))==len(set(itertools.chain(*options)))
        n=fixed_plan(list(map(len,options)),[q-1-x for x in W.values()],[F[h]for h in W])
        todo=[z for a,m in zip(options,n)for z in a[:m]]
        # Every member of the batch is fixed before the first response.
        for z in todo:
            bit=int(B.ask(z));steps.append((*z,bit));update(R,z,bit,T,q)
    assert possibilities(R,F)==1
    return F[next(iter(R))],steps,len(R)

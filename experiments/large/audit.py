"""Acquire and resolve without a reference key. Calls a simulated question interface."""
import os,sys,itertools,json,numpy as np,hashlib,collections
from pathlib import Path
sys.path.insert(0,os.getcwd())
import engine,policy23
from overlays import tags,ranksets
q=8
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,separators=(',',':')))
def load(p):return json.loads(Path(p).read_bytes())
def pools(H):return np.vstack([H,H.sum(0)])
def output(H):
    i,j=np.triu_indices(7,1);return np.sign(pools(H)[:,i]-pools(H)[:,j]).astype('i1')
def scoremap(key,N):
    X=np.frombuffer(key,'u1').reshape(16,-1)
    U=X[:8].repeat(8,axis=0);V=np.tile(X[8:],(8,1))
    def count(A,x,y):return (np.take_along_axis(A,x[:,None,:],2)==y[:,None,:]).sum(2)
    return np.stack([count(N[0],U,V),count(N[1],V,U)],1).reshape(-1,7)
def greedy_hits(L,N):
    e,i,j=np.where(L==1)
    return np.stack([np.stack([np.bincount(e,weights=r.astype(int),minlength=64)for r in (A[e,:,x]==y[:,None]).T],axis=1)for A,x,y in [(N[0],i,j),(N[1],j,i)]],1).reshape(-1,7).astype(int)
def consensus(L,k):
    # Comparator: plurality over support-consistent spanning crosses, ignoring remaining paid evidence.
    P={}
    for e in range(64):
        u,v=np.where(L[e]==1)
        if len(u)==k:P[e]=u,v
    R=collections.Counter()
    for i in range(8):
        if not all(8*i+x in P for x in range(8)):continue
        A=np.stack([P[8*i+j][0]for j in range(8)])
        if np.any(A!=A[0]):continue
        V=np.stack([P[8*i+j][1]for j in range(8)])
        for j in range(8):
            if not all(8*x+j in P for x in range(8)):continue
            U=np.zeros((8,k),int)
            for r in range(8):
                a,b=P[8*r+j];J=np.argsort(b);K=np.argsort(V[j])
                if not np.array_equal(b[J],V[j,K]):break
                U[r,K]=a[J]
            else:
                x=np.vstack([U,V])[:,np.argsort(U[0])].astype('u1')
                R[x.tobytes()]+=1
    if not R:return None
    return min(R,key=lambda w:(-R[w],w))
def structure(W,L):
    if len(W)==1:return [],[],[],[]
    T=engine.sets(W,8);common=set.intersection(*T.values())
    X=[T[k]-common for k in W];assert all(len(m)==8 for m in X)and len(set.union(*X))==8*len(X)
    y=[sum(int(L[t]==1)for t in x)for x in X]
    sets=[sorted(t for t in x if L[t]<0)for x in X]
    return [8-c for c in W.values()],list(map(len,sets)),y,sets
def solve(B,N,P):
    k,_=engine.collect(B,8,P);L=B.X.copy()
    W=engine.crosses(L,8,k)
    alt=consensus(L,k);assert alt
    naive=greedy_hits(L,N);heuristic=scoremap(alt,N)
    s,u,y,C=structure(W,L)
    F=[output(scoremap(key,N))for key in W]
    r=dict(k=k,initial=int((L>=0).sum()),W={h.hex():c for h,c in W.items()},s=s,u=u,y=y,greedy=naive.tolist(),plural=alt.hex(),pluralHits=heuristic.tolist())
    outputs=[]
    for md,I in [('panel',slice(None,-1)),('pooled',slice(-1,None))]:
        f=[a[I].tobytes()for a in F];g=policy23.labels(f);a,b,_=policy23.evaluate(s,u,y,g)
        rec=dict(g=g,A=a,B=b)
        for name in ['adaptive','prefix']:
            B.X[:]=L
            seq,idx=policy23.act(s,u,y,g,C,B,name=='prefix')
            rec[name]=seq;outputs.append(f[idx])
        r[md]=rec
    return r,np.packbits((L>=0).ravel()),b''.join(outputs)
def execute(tag,source):
    A,B,p=ranksets(tag);N=A.argmin(3),B.argmin(3)
    P=[np.argsort(row.ravel()).tolist()for row in p]
    rows=[];masks=[];out=[]
    for board in source(tag):
        r,m,o=solve(board,N,P)
        rows.append(r);masks.append(m);out.append(np.frombuffer(o,'i1'))
    p='proof/'+tag
    dump(p+'.json',rows)
    np.savez_compressed(p+'.npz',mask=masks,output=out)
    dump(p+'.seal', {v:digest(v)for v in [p+'.json',p+'.npz','input/'+tag+'_plans.json','input/'+tag+'_ranks.npz']})
    print('sealed',tag,len(rows),flush=True)

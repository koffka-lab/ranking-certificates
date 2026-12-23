"""Post-seal verification using disjoint paths, independent scores and tree search."""
from pathlib import Path
import numpy as np,sys,os,json,hashlib,csv,collections
sys.path.insert(0,os.getcwd())
import independent as ind,policy23 as pol
from oracle23 import exact,partition,installed_plan_depth
from overlays import tags
def board(h,k,shape):
    V=np.frombuffer(bytes.fromhex(h),'u1').reshape(16,k);B=np.zeros(shape,bool)
    B[np.arange(64).reshape(8,8,1),V[:8,None,:],V[None,8:,:]]=True
    return B
def hits(X,N):
    c=[(x[:,None,:,:]*n).sum((2,3))for x,n in zip([X,X.transpose(0,2,1)],N)]
    return np.stack(c,1).reshape(-1,7)
def stats(H):
    x=np.vstack([H,H.sum(0)]);i,j=np.triu_indices(7,1)
    return np.sign(x[:,i]-x[:,j]).astype('i1'),x==x.max(1,keepdims=True)
def csvwrite(f,rows):
    with open(f,'w',newline='')as v:
        w=csv.DictWriter(v,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def check(tag):
    p='input/'+tag;f='proof/'+tag
    for filename,d in ind.get(f+'.seal').items():assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==d
    jobs=ind.get(p+'_plans.json')['jobs'];tr=ind.get(f+'.json')
    T=np.load(p+'_key.npz')['truth'];k=int(T[0].sum())
    with np.load(p+'_ranks.npz')as z:
        N=[]
        for direction in ['left','right']:
            a=z[direction];assert np.all(np.sort(a,axis=3)==np.arange(1,a.shape[-1]+1))
            N.append(a==1)
    with np.load(f+'.npz')as z:K=z['mask'];O=z['output']
    assert len(tr)==len(K)==len(O)==len(jobs)
    H=hits(T,N);ref,top=stats(H)
    rows=[];cache={}
    def get(h):
        if h not in cache:cache[h]=hits(board(h,k,T.shape),N)
        return cache[h]
    for ix,(r,task) in enumerate(zip(tr,jobs)):
        Y=T.copy();mask=np.unpackbits(K[ix])[:T.size].reshape(T.shape).astype(bool)
        for e,i,j,b in task['force']:Y[e,i,j]=b
        assert (T!=Y).sum()==len(task['force'])<8
        assert mask.sum()==r['initial']and k==ind.infer(mask,Y,8)==r['k']
        W=ind.search(mask,Y,k,8);assert W==r['W'];ind.bound(W,8,k)
        X=[board(h,k,T.shape)for h in r['W']];assert sum(np.array_equal(x,T)for x in X)==1
        s=[8-int(((M!=Y)&mask).sum())for M in X]
        assert [8-i for i in s]==list(r['W'].values())
        F=[stats(get(h))[0]for h in r['W']]
        assert np.array_equal(hits(mask&Y,N),r['greedy'])and np.array_equal(get(r['plural']),r['pluralHits'])
        y=[];u=[];V=[]
        if len(W)>1:
            common=np.logical_and.reduce(X)
            for M in X:
                A=M&~common;assert A.sum()==8
                y.append(int((A&Y&mask).sum()));V.append(list(map(tuple,np.argwhere(A&~mask))));u.append(len(V[-1]))
            assert (r['s'],r['u'],r['y'])==(s,u,y)and sum(y)<=8 and min(y)>0
        offset=0
        for md,J in [('panel',slice(None,-1)),('pooled',slice(-1,None))]:
            gold=ref[J];w=r[md];g=partition(h[J].tobytes()for h in F)
            assert list(g)==w['g']
            a,b=exact(s,u,g)if len(W)>1 else (0,0)
            assert (a,b)==(w['A'],w['B'])and a<=7 and b<=10
            if a:
                val,spec=pol.adaptive(s,u,y,g);assert val==a
                assert installed_plan_depth(s,u,g,V,spec,pol.next_slot)==a
                z=pol.fixed(s,u,g);assert sum(z)==b
                seq=[x for j,t in enumerate(z)for x in V[j][:t]]
            for d,label in enumerate(('adaptive','prefix')):
                pos=0;left=[v.copy()for v in V];alive=s.copy()
                for ell,step in enumerate(w[label]):
                    assert len({l for l,m in zip(g,alive)if m>0})>1
                    v=tuple(step[:3]);bit=step[3];assert not mask[v]and Y[v]==bit
                    if d:assert v==seq[ell]
                    else:
                        j=pol.next_slot(alive,g,left,spec,pos)
                        assert left[j].pop(0)==v
                        pos+=int(bit and j==spec[0])
                    alive=[max(0,z-int(x[v]!=bit))for x,z in zip(X,alive)]
                assert len(w[label])<= (b if d else a)
                assert {h[J].tobytes()for h,l in zip(F,alive)if l}=={gold.tobytes()}
                assert np.array_equal(O[ix,offset:offset+gold.size],gold.ravel())
                offset+=gold.size
            row=dict(tag=tag,case=ix,mode=md,design='target'if ix>=32 else 'ordinary',law=task['law'],k=k,
                faults=len(task['force']),boughtFaults=int(((Y!=T)&mask).sum()),initial=r['initial'],worlds=len(X),classes=len(set(g)),
                A=a,B=b,adaptive=len(w['adaptive']),prefix=len(w['prefix']),signs=gold.size,tied=int((gold==0).sum()))
            for key,method in [('greedy','greedy'),('plural','pluralHits')]:
                q,l=stats(np.array(r[method]))
                row.update({key+'Dif':int((q[J]!=gold).sum()),key+'Rev':int((q[J]*gold<0).sum()),
                            key+'Changed':int((q[J]!=gold).any(1).sum()),key+'Leader':int((l[J]!=top[J]).any(1).sum())})
            rows.append(row)
        assert offset==len(O[ix])
    hitsout=[dict(tag=tag,panel=i//2,reverse=i%2,k=k,**dict(zip(['C','S','L','D','K','AC','SP'],v)))for i,v in enumerate(H)]
    print('verified',tag,len(tr),flush=True)
    return rows,hitsout
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3)as pool:
        result=list(pool.map(check,sys.argv[1:] or tags()))
    if len(result)==16:
        csvwrite('Trials.csv',[v for r,h in result for v in r]);csvwrite('Hits.csv',[v for r,h in result for v in h])

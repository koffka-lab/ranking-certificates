"""Independently rebuild the enrollment and evaluate the ranks in every permitted assignment."""
import numpy as np,sys,os,hashlib,itertools,json,math
from pathlib import Path
sys.path.insert(0,os.getcwd())
from measure import tags
def load(p):return json.loads(Path(p).read_bytes())
def check(name,H):
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==H
def align(T):
    # Assign token names by following the first left view through each partner view.
    k=int(T[0].sum());m=T.shape[1]
    V=np.full((8,k),-1,'i4');V[0]=np.flatnonzero(T[0].any(1))
    for j in range(4):
        d=dict(zip(*np.where(T[j])))
        V[4+j]=[d[u]for u in V[0]]
    for i in range(1,4):
        for j in range(4):
            d=dict(zip(*np.where(T[i*4+j].T)))
            a=[d[x]for x in V[4+j]]
            if j==0:V[i]=a
            else:assert np.array_equal(V[i],a)
    return V,np.array([sorted(set(range(m))-set(u))for u in V])
def status(Y,h):
    # Y has one row per modified assignment. Test adjacent weak groups and inversions directly.
    i=np.argsort(h);ref=h[i];v=Y[:,i]
    delta=v[:,1:]-v[:,:-1]
    change=(np.where(ref[1:]==ref[:-1],delta!=0,delta<=0)).any(1)
    rev=np.zeros(len(v),bool)
    for j in np.flatnonzero(np.diff(ref)>0):
        rev|=v[:,:j+1].max(1)>v[:,j+1:].min(1)
    lead=((v==v.max(1,keepdims=True))!=(ref==ref[-1])).any(1)
    return np.stack([change,rev,lead],1)
def answers(T,V,Z,N,rec,branch):
    # Full common transcript and all binary reply vectors on the differing entries.
    u=rec['person'];W=V.copy()
    for v,z in zip(rec['roles'],rec['spares']):W[v,u]=Z[v,z]
    other=np.zeros_like(T)
    for e in range(16):other[e,W[e//4],W[4+e%4]]=True
    diff=T^other;b=4 if branch==1 else 7
    assert diff.sum()==2*b and (T&other).sum()==T.sum()-b
    def totals(X):
        return sum((X[e] if d==0 else X[e].T)[np.arange(X.shape[1]),N[2*e+d]].sum(1)for e,d in np.ndindex(16,2))
    assert np.array_equal(totals(T),rec['before']) and np.array_equal(totals(other),rec['after'])
    # Count every word restricted to the difference set. Off-set errors increase both distances.
    lo=T[diff];hi=other[diff]
    X=(np.arange(1<<(2*b))[:,None]>>np.arange(2*b))&1
    dist=np.maximum((X!=lo).sum(1),(X!=hi).sum(1))
    assert dist.min()==b and (dist==b).sum()==math.comb(2*b,b)
    mixed=X[(dist==b)&(X.sum(1)==b-(b%2))]
    word=mixed[len(mixed)//2];Y=T.copy();Y[diff]=word
    assert (T!=Y).sum()==(other!=Y).sum()==b
    assert (Y&~T).any() and (T&~Y).any()
    assert np.array_equal(Y[diff],word)
def validate(t):
    src='input/'+t;prefix='calc/'+t
    for p,h in load(prefix+'.seal').items():check(p,h)
    report=load(prefix+'.json');frozen=np.load(prefix+'.npz')['flags']
    with np.load(src+'.npz')as r:
        T=r['truth'];R=r['ranks']
        assert (np.sort(R,axis=-1)==np.arange(1,R.shape[-1]+1)).all()
        preds=(R==1).argmax(-1)
    V,Z=align(T);k=V.shape[1];s=Z.shape[1]
    n=T.shape[1];assert k+s==n
    contributors=[]
    for e,d in np.ndindex(16,2):
        p,q=e//4,4+e%4
        if d:p,q=q,p
        contributors.append((preds[2*e+d][:,V[p]]==V[q]).T.astype('i4'))
    C=np.stack(contributors)
    H=C.sum(1);assert np.array_equal(H.reshape(16,2,7),report['H'])
    base=H.sum(0)
    other=H[:,None,:]-C
    summary=[];offset=0;details=[]
    for subset in [[(v,)for v in range(8)],[(i,j)for i in range(4)for j in range(4,8)]]:
        length=len(subset[0]);b=4 if length==1 else 7
        blocksize=k*s**length;start=offset
        for r in subset:
            count=np.zeros(6,dtype='i8')
            for a in range(0,k,96):
                idx=np.arange(a,min(k,a+96));sz=len(idx)*s**length
                # Generate placement arrays by Cartesian broadcast, then recompute both directions from nominations.
                mats=np.indices((len(idx),)+(s,)*length).reshape(1+length,-1)
                owner=idx[mats[0]];maps=V[:,owner]
                for j,slot in enumerate(r):maps[slot]=Z[slot,mats[j+1]]
                pooled=np.zeros((sz,7),'i4');out=np.zeros((sz,3),bool)
                for h in range(32):
                    e,d=divmod(h,2);x,y=e//4,4+e%4
                    if d:x,y=y,x
                    if x in r or y in r:
                        modified=other[h,owner]+(preds[h][:,maps[x]].T==maps[y,None].T)
                        pooled+=modified
                        out|=status(modified,H[h])
                    else:pooled+=H[h]
                flags=np.hstack([out,status(pooled,base)])
                assert np.array_equal(np.packbits(flags,axis=1)[:,0],frozen[offset:offset+sz]),(t,r,a)
                count+=flags.sum(0);offset+=sz
            assert [*r,blocksize,*count.tolist()]==report['groups'][len(details)]
            details.append([*r,blocksize,*count.tolist()])
        section=frozen[start:offset];S=np.unpackbits(section[:,None],axis=1)[:,:6].sum(0).tolist()
        summary.append([b,len(section),*S])
    assert offset==len(frozen)
    for key,ex in report['examples'].items():answers(T,V,Z,preds,ex,int(key[0]))
    out=dict(tag=t,H=base.tolist(),ties=int((np.diff(np.sort(H,axis=1),axis=1)==0).any(1).sum()),summary=summary,witnesses=len(report['examples']))
    print(out,flush=True)
    Path(prefix+'.verified').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    for t in sys.argv[1:] or tags:validate(t)

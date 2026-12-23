"""CUDA scoring and rank replay with CPU checks. Reference boards are saved separately."""
import numpy as np,sys,os,itertools,json
from pathlib import Path
sys.path.insert(0,os.getcwd())
sys.path.insert(0,str(Path.cwd().parent/'gates'))
from gait import gaitraw
import hashlib
def describe(H,X):
    gaps=[(j[0]-i[0]).days for i,j in H.values()if i[0]!=j[0]]
    views=[hashlib.sha256(v.tobytes()).hexdigest()for x in X.values()for v in x]
    return dict(subjects=len(H),paired=len(gaps),single=len(H)-len(gaps),days=np.percentile(gaps,[0,25,50,75,100]).tolist(),sessions=len(X),samples=len(views),unique=len(set(views)),shape=list(next(iter(X.values())).shape))
def unit(x,axis=-1):return x/np.maximum(np.linalg.norm(x,axis=axis,keepdims=True),1e-19)
def vectors(name,v):
    X=v-v.mean(2,keepdims=True);Y=X
    z=np.fft.rfft(X,2*X.shape[-1],axis=2)
    energy=np.square(abs(z))
    auto=np.fft.irfft(energy,axis=2)[:,:,1:51]
    P=np.log(np.maximum(energy[:,:,1:42],1e-18))
    P-=P.mean(2,keepdims=True)
    desc=[unit(Y.reshape(8,-1)),unit(unit(auto).reshape(8,-1)),unit(unit(P).reshape(8,-1))]
    assert all(np.allclose(np.linalg.norm(u,axis=1),1)for u in desc)
    return desc
def panels(name,H,X):
    rng=np.random.default_rng(23436)
    paired=[];ones=[]
    for i,(a,b)in H.items():(paired if a[0]!=b[0]else ones).append(i)
    perm=lambda A:rng.permutation(sorted(A))
    count=16
    main=np.array_split(perm(paired),count);extras=np.array_split(perm(ones),count)
    for no,(match,single)in enumerate(zip(main,extras)):
        tag=name+str(no).zfill(2);R=[np.concatenate([match,x])for x in np.array_split(single,2)]
        F=[];slots=[]
        for d,r in enumerate(R):
            # Each singleton has the same source on both sides and is selected on only one.
            V=[vectors(name,X[H[i][d if H[i][0][0]!=H[i][1][0] else 0][1]])for i in r]
            W=[np.stack([v[z]for v in V])for z in range(3)]
            P=np.stack([rng.permutation(len(r))for i in range(8)])
            slots.append(r[P])
            F.append([[u[ix,i]for u in W]for i,ix in enumerate(P)])
        yield tag,F,slots,len(match),[(H[i][1][0]-H[i][0][0]).days for i in match]
def process(name):
    import device,score
    H,X=gaitraw()
    info=describe(H,X);print(info,flush=True)
    info['gpu']=device.name;info['blocks']={}
    for tag,F,S,k,days in panels(name,H,X):
        ranks=[[],[]];T=[];diff=0;lists=ties=0
        n=S[0].shape[1];m=S[1].shape[1];assert max(n,m)<256
        for i,j in itertools.product(range(8),repeat=2):
            truth=S[0][i,:,None]==S[1][j,None,:];T.append(truth);assert truth.sum()==k
            gpu=[];cpu=[]
            for l,r in zip(F[0][i],F[1][j]):
                V=np.vstack([l,r]);g=device.mul(V,V.T);c=V@V.T
                diff=max(diff,float(abs(g-c).max()));assert diff<1e-11
                gpu.append(g.round(10));cpu.append(c.round(10))
            for d,(A,B)in enumerate(zip(score.matrices(gpu[0],n),score.matrices(cpu[0],n),strict=True)):
                def ext(L,Q):return np.array(L+[(u[:n,n:].T if d else u[:n,n:])for u in Q[1:]],dtype='f4')
                G=ext(A,gpu);C=ext(B,cpu);R=device.ranks(G.reshape(-1,G.shape[-1])).reshape(G.shape)
                expected=1+np.argsort(np.argsort(-C,axis=2,kind='stable'),axis=2)
                assert np.array_equal(R,expected),(tag,i,j,d,(R!=expected).sum())
                ties+=int(((G==G.max(2,keepdims=True)).sum(2)>1).sum());lists+=G.shape[0]*G.shape[1]
                ranks[d].append(R.astype('u1'))
        p='input/'+tag
        np.savez_compressed(p+'_ranks.npz',left=ranks[0],right=ranks[1])
        np.savez_compressed(p+'_key.npz',truth=T)
        info['blocks'][tag]=dict(n=n,m=m,k=k,lists=lists,ties=ties,max_error=diff,gap=float(np.median(days)))
        print(tag,info['blocks'][tag],flush=True)
    Path('input/'+name+'.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':
    import device
    try:process('gait')
    finally:device.close()

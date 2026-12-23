"""Frozen measurements on GPU, with separately computed CPU similarities and top-hit checks."""
from pathlib import Path
import hashlib,sys,os,itertools,json,time
import numpy as np
sys.path.insert(0,os.getcwd())
import cohorts,score,device as gpu
def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True);assert np.isfinite(norm).all() and np.all(norm>0)
    return x/norm
def features(x):
    # Never normalize across individuals or use labels in any representation.
    x=x.astype('f8')
    if x.shape[1]==12:
        u=np.sign(x)*np.log1p(np.abs(x))
        return [unit(z)for z in (u.mean(1),np.median(u,axis=1),u.std(1))]
    assert x.shape[1:]==(700,12)
    X=x.transpose(0,2,1);X-=X.mean(2,keepdims=True)
    out=[]
    for step in [1,2,4,8,16,32,64]:
        y=abs(X[:,:,step:]-X[:,:,:-step])
        out.append(np.log1p(np.quantile(y,[.1,.25,.5,.75,.9,.95,.99],axis=2).transpose(1,0,2)).reshape(len(y),-1))
    U=np.fft.rfft(X,n=1400);ac=np.fft.irfft(abs(U)**2)[:,:,1:101]
    w=np.lib.stride_tricks.sliding_window_view(X,256,axis=2)[:,:,::128]
    P=np.log((abs(np.fft.rfft(w*np.hanning(256)))**2).mean(2)[:,:,1:]+1e-12)
    P-=P.mean(2,keepdims=True)
    def channels(z):
        Z=z/np.maximum(np.linalg.norm(z,axis=2,keepdims=True),1e-16)
        return unit(Z.reshape(len(z),-1))
    return [unit(np.concatenate(out,axis=1)),channels(ac),channels(P)]
def extract(X):
    parts=[features(X[i:i+96])for i in range(0,len(X),96)]
    return [np.vstack(a)for a in zip(*parts)]
def digest(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def measure(tag,data,meta,folder):
    start=time.time()
    seed=82610+['C2','C36','sim'].index(tag)
    n=data.shape[1];k=n-16;assert k>0
    rng=np.random.default_rng(seed)
    # common index runs first, followed by 16 distinct one-sided records on each side
    shuffle=np.array([rng.permutation(n)for _ in range(8)])
    refs=np.argsort(shuffle,axis=1)[:,:k]
    desc=[extract(row[order])for row,order in zip(data,shuffle)]
    assert len(desc)==8
    log=dict(tag=tag,seed=seed,n=n,k=k,q=4,lists=n*32*7,stats=meta,device=gpu.name,driver=gpu.version.value,
             raw=digest(data),descriptor_digests=[digest(np.vstack(col))for col in zip(*desc)],dims=[x.shape[1] for x in desc[0]])
    diff=0.;li=[];nround=0
    from collections import Counter
    initial=Counter(gpu.launched)
    for i,j in itertools.product(range(4),range(4,8)):
        GG=[];CC=[]
        for idx,(l,r)in enumerate(zip(desc[i],desc[j])):
            X=np.vstack([l,r])if not idx else l;Y=X if not idx else r
            G=gpu.mul(X,Y.T);C=X@Y.T
            diff=max(diff,float(abs(G-C).max()));assert diff<1e-11
            G=G.round(10);C=C.round(10)
            nround+=int((G!=C).sum());GG.append(G);CC.append(C)
        D=[]
        for direct,(g,c)in enumerate(zip(score.matrices(GG[0],n),score.matrices(CC[0],n),strict=True)):
            A=np.array(g+[(x.T if direct else x)for x in GG[1:]],'f4')
            B=np.array(c+[(x.T if direct else x)for x in CC[1:]],'f4')
            P=gpu.top(A)
            assert np.array_equal(P[...,0],B.argmax(2))
            assert np.array_equal(P[...,1],n-1-B[...,::-1].argmax(2))
            D.append(P.astype('u2'))
        li.append(D)
    both=np.array(li)
    log.update(max_diff=diff,round_mismatch=nround,top_ties=int((both[...,0]!=both[...,1]).sum()),
               kernels=dict(Counter(gpu.launched)-initial))
    assert log['kernels']=={'mat64':48,'topnom':32}
    p=folder/tag
    np.savez_compressed(str(p)+'.npz',positions=refs.astype('u2'),best=both[...,0],last=both[...,1])
    p.with_suffix('.json').write_text(json.dumps(log,indent=2,sort_keys=True))
    print(tag,n,k,'lists',log['lists'],'ties',log['top_ties'],'error',diff,'seconds',round(time.time()-start,1),flush=True)
def main():
    if sys.argv[1]=='smoke':
        rng=np.random.default_rng(123)
        for shape in [(700,12),(12,232)]:measure('sim',rng.normal(size=(8,44,*shape)),{},Path('tmp'))
        return
    lock=json.loads(Path('Lock.json').read_bytes())
    for name,v in lock['sources'].items():assert cohorts.hashfile(Path(name))==v,name
    folder=Path(sys.argv[2])if len(sys.argv)>2 else Path('input');folder.mkdir(exist_ok=True,parents=True)
    assert sys.argv[1]=='ecg'
    for v in cohorts.ecg():measure(*v,folder)
if __name__=='__main__':
    try:main()
    finally:gpu.close()

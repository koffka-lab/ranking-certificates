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
    assert x.shape[1:]in [(350,12),(700,12)]
    X=x.transpose(0,2,1);X-=X.mean(2,keepdims=True)
    out=[]
    for step in [1,2,4,8,16,32,64]:
        y=abs(X[:,:,step:]-X[:,:,:-step])
        out.append(np.log1p(np.quantile(y,[.1,.25,.5,.75,.9,.95,.99],axis=2).transpose(1,0,2)).reshape(len(y),-1))
    U=np.fft.rfft(X,n=2*x.shape[1]);ac=np.fft.irfft(abs(U)**2)[:,:,1:101]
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
    assert x.shape[1:]in [(350,12),(700,12)]
    X=x.transpose(0,2,1);X-=X.mean(2,keepdims=True)
    out=[]
    for step in [1,2,4,8,16,32,64]:
        y=abs(X[:,:,step:]-X[:,:,:-step])
        out.append(np.log1p(np.quantile(y,[.1,.25,.5,.75,.9,.95,.99],axis=2).transpose(1,0,2)).reshape(len(y),-1))
    U=np.fft.rfft(X,n=2*x.shape[1]);ac=np.fft.irfft(abs(U)**2)[:,:,1:101]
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

from enroll import roster
def solve(tag,X,folder):
    start=time.time()
    k=X.shape[1]-16;assert X.shape==(2,k+16,2800,12)
    meta=dict(tag=tag,k=k,raw=digest(X),gpu=gpu.name,version=gpu.version.value,designs={})
    arrays={}
    for q in (4,8):
        raw=X.reshape(2,k+16,q,2800//q,12).transpose(0,2,1,3,4).reshape(2*q,k+16,2800//q,12)
        f=[extract(x)for x in raw]
        seed=934300+10000*int(tag[0]=='B')+int(tag[1:])*10+q
        rng=np.random.default_rng(seed)
        full=np.stack([rng.permutation(k+16)for _ in range(2*q)])
        G=[];C=[];error=0;changed=0
        for channel in zip(*f):
            A=np.vstack(channel)
            Y=gpu.mul(A,A.T);Z=A@A.T
            error=max(error,float(abs(Y-Z).max()))
            assert error<1e-11
            G.append(Y.round(10));C.append(Z.round(10));changed+=int((G[-1]!=C[-1]).sum())
        for s in (4,16):
            n=k+s;name=f'{q}_{s}'
            indices=full[full<n].reshape(2*q,n)
            U=indices.argsort(1)[:,:k].astype('i2')
            pos=indices+np.arange(2*q)[:,None]*(k+16)
            results=[];truth=[]
            for i,j in itertools.product(range(q),range(q,2*q)):
                ix=np.r_[pos[i],pos[j]]
                mats=[t[np.ix_(ix,ix)]for t in G];reps=[t[np.ix_(ix,ix)]for t in C]
                forward=list(score.matrices(mats[0],n))
                checked=list(score.matrices(reps[0],n))
                for direction in [0,1]:
                    def build(v,m):return np.asarray(v[direction]+[(a[n:,:n]if direction else a[:n,n:])for a in m[1:]],'f4')
                    results.append(build(forward,mats));truth.append(build(checked,reps))
            P=gpu.top(np.array(results))
            D=np.array(truth)
            assert np.array_equal(D.argmax(-1),P[...,0])
            assert np.array_equal(n-1-D[...,::-1].argmax(-1),P[...,1])
            arrays[name+'U']=U;arrays[name+'P']=P.astype('i2')
            meta['designs'][name]=dict(q=q,s=s,n=n,seed=seed,lists=int(P.size//2),top_ties=int(np.count_nonzero(P[...,0]!=P[...,1])),maxdiff=error,rounded=changed)
    np.savez_compressed(folder/(tag+'.npz'),**arrays)
    (folder/(tag+'.json')).write_text(json.dumps(meta,indent=2,sort_keys=True))
    if int(tag[1:])%10==1:print(tag,'measured',k,'sec',round(time.time()-start,2),flush=True)
def part(j):
    tag,x,folder=j
    b=gpu.launched.copy()
    solve(tag,x,folder)
    return [gpu.launched[key]-b.get(key,0) for key in ('mat64','topnom')]
def run():
    folder=Path(sys.argv[1]if len(sys.argv)>1 else 'input');folder.mkdir(exist_ok=True)
    if folder.name=='tmp':
        solve('A001',np.random.default_rng(9).normal(size=(2,32,2800,12)),folder);return
    lock=json.loads(Path('Lock.json').read_bytes())
    for f,h in lock['files'].items():assert cohorts.hashfile(Path(f))==h
    groups,report=roster()
    (folder/'Enrollment.json').write_text(json.dumps(report,indent=2,sort_keys=True))
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn'))as ex:
        check=list(ex.map(part,[(tag,x,folder)for tag,x in groups]))
    assert all(v==[6,4]for v in check)
    print('PASS',gpu.name,np.sum(check,axis=0),len(groups),'rosters',flush=True)
if __name__=='__main__':
    try:run()
    finally:gpu.close()

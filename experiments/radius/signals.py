"""Private data stream. No images, profiles, targets or demographics used."""
import sys,os,struct,zipfile,io,json,re,hashlib,itertools,collections
from pathlib import Path
import numpy as np
sys.path.insert(0,os.getcwd())
def md5(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'md5').hexdigest()
def unit(x):
    v=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.maximum(v,1e-30)
def temporal(x,gait):
    if gait:
        z=x-x.mean(1,keepdims=True)
        primary=unit(z.ravel())
    else:
        z=np.diff(x,axis=1)
        # Multi-lag movement distribution. No stimulus locations and no fused identities.
        blocks=[]
        for step in [1,2,4,8,16,32,64]:
            delta=(x[:,step:]-x[:,:-step])*(250/step)
            signals=np.vstack([abs(delta),np.linalg.norm(delta,axis=0)])
            blocks.append(np.log1p(np.quantile(signals,[.05,.1,.25,.5,.75,.9,.95,.98,.99,.995],axis=1)).ravel())
        primary=unit(np.concatenate(blocks))
    z=z-z.mean(1,keepdims=True)
    Z=np.fft.rfft(z,n=2*z.shape[1]);ac=np.fft.irfft(abs(Z)**2)[:,1:(51 if gait else 101)]
    if gait:ps=abs(Z[:,1:42])**2
    else:
        frames=np.lib.stride_tricks.sliding_window_view(z,256,axis=1)[:,::128,:]
        ps=(abs(np.fft.rfft(frames*np.hanning(256),axis=2))**2).mean(1)[:,1:]
    ps=np.log(np.maximum(1e-18,ps));ps-=ps.mean(1,keepdims=True)
    return [primary,unit(unit(ac).ravel()),unit(unit(ps).ravel())]
def gaze_features(data,desktop):
    X=np.loadtxt(io.BytesIO(data),delimiter=',',skiprows=1,usecols=(0,1,2,3)if desktop else(0,1,2))
    if not np.isfinite(X[:,0]).all()or (np.diff(X[:,0])<0).any():return
    blocks=[];lost=[]
    for w in np.array_split(X,4):
        good=np.isfinite(w[:,1:3]).all(1)
        if desktop:good&=w[:,3]==0
        if good.sum()<2:return
        t=w[:,0];grid=np.arange(t[0],t[-1],4.)
        if len(grid)<256:return
        Y=np.stack([np.interp(grid,t[good],a[good])for a in w[:,1:3].T])
        F=temporal(Y,False)
        if any(not np.isfinite(a).all()or np.linalg.norm(a)<.99999 for a in F):return
        blocks.append(F);lost.append(float(1-good.mean()))
    return blocks,lost
def paired(kind,root):
    p=root/(kind+'.zip');desktop=kind=='gaze'
    item=json.loads((root/(kind+'.json')).read_bytes())['files'][0]
    assert p.stat().st_size==item['size']and md5(p)==item['computed_md5']
    tasks={};raw=set();fail=[];valid=[]
    pattern=re.compile(r'S_([12])(\d{3})_S([12])_(?:5_)?RAN\.csv$',re.I)
    def sample(z,key):
        match=pattern.search(key)
        if not match:return
        r,pid,s=map(int,match.groups())
        if r==2 and s!=1:return
        i=(r,s,pid);assert i not in tasks
        data=z.read(key);h=hashlib.sha256(data).digest();assert h not in raw;raw.add(h)
        x=gaze_features(data,desktop)
        if x is None:fail.append(i);return
        tasks[i]=x[0];valid.extend(x[1])
    with zipfile.ZipFile(p)as z:
        for name in sorted(z.namelist()):
            if desktop:
                if not re.fullmatch(r'Round_[12]/Subject_[12]\d{3}\.zip',name):continue
                with zipfile.ZipFile(io.BytesIO(z.read(name)))as zz:
                    for fn in zz.namelist():sample(zz,fn)
            else:sample(z,name)
    counts=collections.Counter((r,s)for r,s,i in tasks);assert len(counts)==3,counts
    print(kind,'valid',counts,'unusable',len(fail),flush=True)
    stats=dict(source=kind,raw=len(raw),usable=len(tasks),unusable=len(fail),missing=np.percentile(valid,[0,50,95,100]).tolist(),counts=[counts[k]for k in [(1,1),(1,2),(2,1)]])
    for second,tag in [((1,2),'near'),((2,1),'later')]:
        pairs={i:[tasks[1,1,i],tasks[*second,i]] for r,s,i in sorted(tasks)if (r,s)==(1,1)and (*second,i)in tasks}
        assert len(pairs)>5
        yield kind+tag,pairs,stats
def gait(root):
    sys.path.insert(0,str(Path.cwd().parent/'gates'))
    from gait import load
    V,info=load(root)
    F={i:[[temporal(u,True)for u in X]for X in v]for i,v in V.items()}
    yield 'gait',F,info

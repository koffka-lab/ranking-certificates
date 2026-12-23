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
    for w in np.array_split(X,22):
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

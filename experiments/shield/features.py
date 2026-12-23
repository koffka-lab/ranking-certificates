import hashlib
import numpy as np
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

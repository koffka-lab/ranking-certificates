"""Predefined no-fit transforms. Read gated files only. Compare CUDA scores and CPU calculations."""

def _directory(variable):
    # Configure input roots outside the checkout. No implicit directory lookup.
    import os
    from pathlib import Path
    value = os.environ.get(variable)
    if not value or not Path(value).is_absolute():
        raise RuntimeError(f"Set {variable} to an absolute directory")
    directory = Path(value).resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(variable)
    return directory

import json,hashlib,os,sys
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from enroll import sha
import device

lo=np.array([.03522629188570953,-.08544127388202666,-.13501102001025458,.45987750211849154,.8068915093110928,.3326705529500826])
hi=lo[::-1]*(-1.)**np.arange(6)
freq=np.arange(125)+.5
dct=np.cos(np.pi*freq[:,None]*np.arange(32)/125)*np.sqrt(2/125)
dct[:,0]/=np.sqrt(2)
def feature(x):
 f=np.fft.rfftfreq(len(x),d=1/250)
 filt=1/np.sqrt((1+(.25/np.maximum(f,1e-8))**8)*(1+(f/40)**8));filt[0]=0
 y=np.fft.irfft(np.fft.rfft(x)*filt,n=len(x))
 assert np.isfinite(y).all() and np.std(y)>0
 a=abs(y);ii=np.arange(64,len(x)-63)
 ii=ii[(a[ii]>=a[ii-1])&(a[ii]>a[ii+1])]
 peaks=[]
 for t in ii[np.argsort(-a[ii],kind='stable')]:
  if all(abs(int(t)-j)>=75 for j in peaks):peaks.append(int(t))
  if len(peaks)>=max(1,len(x)//250):break
 assert peaks
 z=np.mean([y[t-64:t+64]for t in peaks],0);z-=z.mean()
 assert np.linalg.norm(z)>0
 detail=[];s=z.copy()
 for h in range(5):
  idx=(np.arange(0,len(s),2)[:,None]-np.arange(6))%len(s)
  detail.append(s[idx]@hi);s=s[idx]@lo
 coef=np.concatenate(detail)
 assert abs(np.sum(z*z)-np.sum(coef**2)-np.sum(s*s))<1e-8*(1+np.sum(z*z))
 c=np.correlate(y,y,'full')[len(y)-1:len(y)+124];ac=c/c[0]@dct
 v=np.clip(((np.clip(y/y.std(),-4,4)+4)*4).astype(int),0,31)
 bins=np.bincount(32*v[:-10]+v[10:],minlength=1024)
 return [z/np.linalg.norm(z),coef,ac,np.sqrt(bins/bins.sum())],len(peaks)
def main():
 hashes=json.loads((D/'Lock.json').read_bytes())
 for f,h in hashes.items():assert sha(D/f)==h
 gate=json.loads((D/'Eligibility.json').read_bytes())
 rng=np.random.default_rng(930771)
 res={'gpu':device.name,'cudaDriver':device.version.value,'rules':['correlation','db3-L1','AC-DCT','delay'], 'cohorts':[]}
 traces=[];blocks=set()
 with np.load(_directory('HEARTPRINT_SOURCE')/'eligible.npz') as data:
  for tag in ('unique2','unique3R','linked2','linked3R'):
   X=data[tag]
   assert hashlib.sha256(X.tobytes()).hexdigest()==gate['selectedHashes'][tag]
   for indices in np.array_split(rng.permutation(len(X)),5 if tag=='linked2'else 1):
    n=len(indices);s=n//4;k=n-2*s;a=n-s
    slots=np.array([[rng.permutation(h)for _ in range(8)]for h in (indices[s:],indices[:-s])])
    xx=[];count=[]
    for h in range(2):
     for j in range(8):
      for p in slots[h,j]:
       w=np.array_split(X[p,h,j//4],4)[j%4]
       key=hashlib.sha256(w.tobytes()).hexdigest()
       assert key not in blocks
       blocks.add(key);v,m=feature(w);xx.append(v);count.append(m)
    T=(slots[0,:,None,:,None]==slots[1,None,:,None,:]).reshape(64,a,a)
    assert (T.sum((1,2))==k).all()
    gpu=[];cpu=[];dis=[]
    for i,fn in enumerate(['mat64','lone','ltwo','mat64']):
     u,b=np.split(np.stack([x[i]for x in xx]),2)
     if i in (0,3):ref=u@b.T
     elif i==1:ref=-np.abs(u[:,None]-b).sum(-1)
     else:ref=-np.square(u[:,None]-b).sum(-1)
     pred=device.mul(u,b.T,fn)*(1 if i in (0,3)else -1)
     assert np.allclose(ref,pred,rtol=1e-11,atol=1e-11)
     dis.append(float(abs(ref-pred).max()))
     def shape(M):return M.round(10).astype('f4').reshape(8,a,8,a).transpose(0,2,1,3).reshape(64,a,a)
     gpu.append(shape(pred));cpu.append(shape(ref))
    gpu,cpu=np.stack(gpu,1),np.stack(cpu,1)
    ranks=[];hits=np.zeros(4,int);ties=np.zeros(4,int)
    for h in (0,1):
     x,y,g=(gpu,cpu,T) if h==0 else (gpu.swapaxes(-1,-2),cpu.swapaxes(-1,-2),T.swapaxes(-1,-2))
     ordered=device.ranks(x.reshape(-1,a)).reshape(x.shape)
     baseline=np.argsort(np.argsort(-y,axis=-1,kind='stable'),axis=-1)+1
     assert np.array_equal(ordered,baseline)
     ranks.append(ordered.astype('u1'))
     hits+=((ordered==1)&g[:,None]).sum((0,2,3))
     ties+=((x==x.max(3,keepdims=True)).sum(3)>1).sum((0,2))
    idx=len(res['cohorts']);name='panel%d.npz'%idx
    np.savez_compressed(D/name,truth=T,left=ranks[0],right=ranks[1])
    res['cohorts'].append(dict(tag=tag,n=n,k=k,a=a,blocks=16*a,peakCounts=np.bincount(count,minlength=4).tolist(),maxError=dis,lists=128*a*4,hits=hits.tolist(),ties=ties.tolist(),sha=sha(D/name)))
 res['kernels']=device.launched
 (D/'Measured.json').write_text(json.dumps(res,indent=2))
 print(res['gpu'],res['kernels'])
 for c in res['cohorts']:print(c['tag'],c['n'],c['k'],c['hits'],c['ties'],c['peakCounts'])
if __name__=='__main__':
 try:main()
 finally:device.close()

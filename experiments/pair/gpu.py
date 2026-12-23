"""Use established feature functions and fixed GPU scoring on fresh subjects."""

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

from pathlib import Path
import sys,json,hashlib
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'shield'))
import device
from measure import matrices
def unit(X):
 norm=np.linalg.norm(X,axis=-1,keepdims=True)
 return X/np.where(norm>0,norm,1.)
def features(X,gait):
 if gait:
  # (batch,trials,time,channel)
  v=X.mean(1);c=v-v.mean(1,keepdims=True)
  blocks=[v,c,np.diff(v,axis=1)]
  return [unit(t.reshape(len(X),-1))for t in blocks]
 V=X.astype(float).transpose(0,2,1)
 V-=V.mean(-1,keepdims=True)
 inc=[]
 for step in (1,2,4,8,16,32,64):
  z=np.abs(V[...,step:]-V[...,:-step])
  inc.append(np.log1p(np.quantile(z,[.1,.25,.5,.75,.9,.95,.99],axis=2).transpose(1,0,2)).reshape(len(z),-1))
 c=np.fft.irfft(abs(np.fft.rfft(V,n=350))**2)[:,:,1:101]
 p=np.log(abs(np.fft.rfft(V*np.hanning(175)))[:,:,1:]**2+1e-12)
 p-=p.mean(-1,keepdims=True)
 return [unit(np.concatenate(inc,1)),unit(unit(c).reshape(len(X),-1)),unit(unit(p).reshape(len(X),-1))]
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def run(src,out):
 rows=[]
 for design in json.loads((D/'Eligible.json').read_bytes())['designs']:
  kind=design['name'];n=design['n'];k=design['k']
  X=np.load(src/(kind+'.npy'),mmap_mode='r')
  assert digest(X)==design['sha']
  for val in X:
   i=len(rows)
   Z=val.reshape(2,n,8,175,12).transpose(0,2,1,3,4).reshape(16,n,175,12)
   rng=np.random.default_rng(941000+i)
   idx=np.stack([rng.permutation(n)for _ in range(16)])
   key=idx.argsort(1).astype('i2')
   F=features(Z[np.arange(16)[:,None],idx].reshape((16*n,)+Z.shape[2:]),False)
   scores=[];refs=[];err=[]
   for a in F:
    l,r=np.split(a,2)
    cpu=l@r.T;gpu=device.mul(l,r.T)
    err.append(float(np.max(np.abs(cpu-gpu))));assert max(err)<1e-10
    for A,value in ((scores,gpu),(refs,cpu)):
     A.append(value.reshape(8,n,8,n).transpose(0,2,1,3).reshape(64,n,n))
   a=matrices(scores);b=matrices(refs);R=[]
   V=key[:,:k];T=np.zeros((64,n,n),bool)
   T[np.arange(64).reshape(8,8,1),V[:8,None],V[None,8:]]=1
   hits=np.zeros(5,int);ties=hits.copy()
   for M,J,t in [(a,b,T),(a.swapaxes(-1,-2),b.swapaxes(-1,-2),T.swapaxes(1,2))]:
    r=device.ranks(M.reshape(-1,n)).reshape(M.shape)
    ref=np.argsort(np.argsort(-J,axis=-1,kind='stable'),axis=-1)+1
    assert np.array_equal(r,ref)
    R.append(r.astype('u1'));hits+=((r==1)&t[:,None]).sum((0,2,3))
    ties+=((M==M.max(-1,keepdims=True)).sum(3)>1).sum((0,2))
   R=np.stack(R)
   np.savez_compressed(out/('r%03d.npz'%i),r=R,v=key)
   rows.append(dict(name=kind,k=k,n=n,maxerr=max(err),lists=128*5*n,hits=hits.tolist(),ties=ties.tolist(),r=digest(R),v=digest(key)))
   if i%16==0:print(i,flush=True)
 result=dict(gpu=device.name,kernels=device.launched,rosters=rows)
 (out/'GPU.json').write_text(json.dumps(result,indent=2))
 print(result['gpu'],result['kernels'],len(rows),sum(t['lists']for t in rows),max(t['maxerr']for t in rows))
if __name__=='__main__':
 try:run(_directory('STUDY_SCRATCH'),D)
 finally:device.close()

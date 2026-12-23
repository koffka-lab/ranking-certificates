"""Generate frozen-system rankings on disjoint cores. Retain only anonymous equality patterns."""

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
 rows=[];total=[]
 for kind in ['Gait','ECG']:
  X=np.load(src/(kind.lower()+'.npy'),mmap_mode='r')
  assert digest(X)==json.loads((D/(kind+'.json')).read_bytes())['sha']
  gait=kind=='Gait'
  for val in X:
   i=len(rows);n=val.shape[1];k=n-4
   if gait:
    Z=val[:,:,:,2:98].reshape(2,n,3,8,12,6).transpose(0,3,1,2,4,5).reshape(16,n,3,12,6)
    first=Z[:,:,0,0,:]
   else:
    Z=val.reshape(2,n,8,175,12).transpose(0,2,1,3,4).reshape(16,n,175,12)
    first=Z[:,:,0,:]
   rng=np.random.default_rng(877000+i)
   idx=np.stack([rng.permutation(n)for _ in range(16)])
   key=idx.argsort(1).astype('i2')
   tokens=[]
   for c in [1,first.shape[2]]:
    cuts=[]
    for v in [*range(7),*range(8,15)]:
     # Make the two packet copies before shuffling. Anonymize token labels within a cut.
     shifted=first[v+1,:,:c].copy()
     pair=np.stack([shifted[idx[v]],first[v+1,idx[v+1],:c]])
     assert np.array_equal(pair[0,key[v]],pair[1,key[v+1]])
     _,m=np.unique(pair.reshape(2*n,c),axis=0,return_inverse=True)
     cuts.append(rng.permutation(n)[m].reshape(2,n))
    tokens.append(cuts)
   token=np.array(tokens,dtype='i2')
   F=features(Z[np.arange(16)[:,None],idx].reshape((16*n,)+Z.shape[2:]),gait)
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
   np.savez_compressed(out/('p%02d.npz'%i),r=R,v=key,t=token)
   rows.append(dict(name=kind,k=k,maxerr=max(err),lists=128*5*n,hits=hits.tolist(),ties=ties.tolist(),r=digest(R),v=digest(key),t=digest(token),collisions=[sum(n-len(set(y[0]))for y in x)for x in token]))
   if i%12==0:print(kind,i,flush=True)
 result=dict(gpu=device.name,kernels=device.launched,rosters=rows)
 (out/'Measured.json').write_text(json.dumps(result,indent=2))
 print(result['gpu'],result['kernels'],len(rows),sum(t['lists']for t in rows),max(t['maxerr']for t in rows))
if __name__=='__main__':
 try:run(_directory('STUDY_SCRATCH'),D)
 finally:device.close()

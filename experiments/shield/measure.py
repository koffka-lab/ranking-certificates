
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

import numpy as np,sys,hashlib,json
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from features import extract,digest
import device
def matrices(M):
 x,u,v=M
 def z(x):return (x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1e-15)
 def c(x):return np.sort(x,axis=-1)[:,:,-10:].mean(-1,keepdims=True)
 y=x.swapaxes(-1,-2)
 return np.stack([x,u,v,(z(x)+z(y).swapaxes(-1,-2))/2,2*x-c(x)-c(y).swapaxes(-1,-2)],axis=1).round(10).astype('f4')
def run(data,out):
 G=json.loads((D/'Cohort.json').read_bytes())
 res=dict(gpu=device.name,driver=device.version.value,systems=['increments','autocorrelation','spectrum','s-norm','CSLS'],boards=[])
 with np.load(data)as f:
  for i,k in enumerate(G['sizes']):
   n=k+4
   X=f['x%d'%i];assert X.shape==(2,n,2800,12) and digest(X)==G['hashes'][i]
   Z=X.reshape(2,n,8,350,12).transpose(0,2,1,3,4).reshape(16,n,350,12)
   rng=np.random.default_rng(716000+i)
   idx=np.stack([rng.permutation(n)for _ in range(16)])
   F=extract(Z[np.arange(16)[:,None],idx].reshape(16*n,350,12))
   scores=[];refs=[];err=[]
   for a in F:
    l,r=np.split(a,2)
    cpu=l@r.T;gpu=device.mul(l,r.T)
    err.append(float(np.max(np.abs(cpu-gpu))));assert max(err)<1e-10
    for A,value in ((scores,gpu),(refs,cpu)):
     A.append(value.reshape(8,n,8,n).transpose(0,2,1,3).reshape(64,n,n))
   a=matrices(scores);b=matrices(refs);R=[]
   coord=idx.argsort(1)
   V=coord[:,:k];T=np.zeros((64,n,n),bool)
   T[np.arange(64).reshape(8,8,1),V[:8,None],V[None,8:]]=1
   hits=np.zeros(5,int);ties=hits.copy()
   for M,J,t in [(a,b,T),(a.swapaxes(-1,-2),b.swapaxes(-1,-2),T.swapaxes(1,2))]:
    r=device.ranks(M.reshape(-1,n)).reshape(M.shape)
    ref=np.argsort(np.argsort(-J,axis=-1,kind='stable'),axis=-1)+1
    assert np.array_equal(r,ref)
    R.append(r.astype('u1'));hits+=((r==1)&t[:,None]).sum((0,2,3))
    ties+=((M==M.max(-1,keepdims=True)).sum(3)>1).sum((0,2))
   R=np.stack(R)
   np.savez_compressed(out/('r%03d.npz'%i),r=R,v=coord.astype('i2'))
   res['boards'].append(dict(k=k,maxerr=max(err),lists=128*5*n,hits=hits.tolist(),ties=ties.tolist(),r=digest(R),v=digest(coord.astype('i2'))))
   if i%15==0:print('GPU',i+1,'of',len(G['sizes']),flush=True)
 res.update(kernels=device.launched,totalLists=sum(g['lists']for g in res['boards']),maxError=max(g['maxerr']for g in res['boards']))
 (out/'Scores.json').write_text(json.dumps(res,indent=2))
 print(res['gpu'],res['kernels'],res['totalLists'],res['maxError'])
if __name__=='__main__':
 try:run(_directory('STUDY_SCRATCH')/'eligible.npz',D)
 finally:device.close()

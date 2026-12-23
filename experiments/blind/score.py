"""Score unseen cross-session records using previously frozen representations and CUDA kernels."""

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
import sys,numpy as np,json,hashlib
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent/p) for p in ('shield','radius')]
import device,signals
from measure import matrices
from features import extract,digest
def score(src,out):
 E=json.loads((src/'ECG.json').read_bytes());G=json.loads((src/'Eye.json').read_bytes())
 where=0;measurements=[]
 with np.load(src/'eligible.npz')as f,np.load(src/'eye.npz')as eye:
  assert hashlib.sha256(b''.join(eye[x].tobytes()for x in eye.files)).hexdigest()==G['sha']
  gaze={x:eye[x]for x in eye.files}
  for i,rec in enumerate(E['boards']+G['boards']):
   k=int(rec['k']);n=k+4
   idx=np.stack([np.random.default_rng(9540000+16*i+v).permutation(n)for v in range(16)])
   coord=idx.argsort(1).astype('i2')
   if i<len(E['boards']):
    X=f['x%d'%i];assert digest(X)==rec['sha']
    Z=X.reshape(2,n,8,350,12).transpose(0,2,1,3,4).reshape(16,n,350,12)
    F=extract(Z[np.arange(16)[:,None],idx].reshape(16*n,350,12))
   else:
    a=i-len(E['boards'])
    X=[signals.temporal(gaze[f'{a}_{v//8}_{j}_{v%8}'],False)for v in range(16)for j in idx[v]]
    F=[np.stack(q)for q in zip(*X)]
   scores=[];refs=[];err=[]
   for a in F:
    l,r=np.split(a,2)
    cpu=l@r.T;gpu=device.mul(l,r.T)
    err.append(float(np.max(np.abs(cpu-gpu))));assert max(err)<1e-10
    for A,value in ((scores,gpu),(refs,cpu)):
     A.append(value.reshape(8,n,8,n).transpose(0,2,1,3).reshape(64,n,n))
   a=matrices(scores);b=matrices(refs);R=[]
   V=coord[:,:k];T=np.zeros((64,n,n),bool)
   T[np.arange(64).reshape(8,8,1),V[:8,None],V[None,8:]]=1
   hits=np.zeros(5,int);ties=hits.copy()
   for M,J,t in [(a,b,T),(a.swapaxes(-1,-2),b.swapaxes(-1,-2),T.swapaxes(1,2))]:
    r=device.ranks(M.reshape(-1,n)).reshape(M.shape)
    ref=np.argsort(np.argsort(-J,axis=-1,kind='stable'),axis=-1)+1
    assert np.array_equal(r,ref)
    R.append(r.astype('u1'));hits+=((r==1)&t[:,None]).sum((0,2,3))
    ties+=((M==M.max(-1,keepdims=True)).sum(3)>1).sum((0,2))
   R=np.stack(R);np.savez_compressed(out/('u%02d.npz'%i),r=R,v=coord)
   measurements.append(dict(kind=rec['kind'],k=k,maxerr=max(err),lists=128*5*n,hits=hits.tolist(),ties=ties.tolist(),r=digest(R),v=digest(coord)))
   print(i,k,flush=True)
 res=dict(gpu=device.name,kernels=device.launched,boards=measurements,totalLists=sum(g['lists']for g in measurements),maxError=max(g['maxerr']for g in measurements))
 (out/'Scored.json').write_text(json.dumps(res,indent=2))
 print(res['gpu'],res['kernels'],res['totalLists'],res['maxError'])
if __name__=='__main__':
 try:score(_directory('STUDY_SCRATCH'),D)
 finally:device.close()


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
import numpy as np,json,hashlib,sys
D=Path(__file__).resolve().parent
def run(src,out):
 meta=json.loads((D/'Measured.json').read_bytes())['rosters']
 i=0
 for tag in ('Gait','ECG'):
  X=np.load(src/(tag.lower()+'.npy'),mmap_mode='r')
  assert hashlib.sha256(X.tobytes()).hexdigest()==json.loads((D/(tag+'.json')).read_bytes())['sha']
  for h in X:
   with np.load(D/('p%02d.npz'%i))as f:key=f['v'];T=f['t'][1]
   n=key.shape[1]
   if tag=='Gait':A=h[:,:,0,2:98].reshape(2,n,8,12,6).transpose(0,2,1,3,4).reshape(16,n,12,6)
   else:A=h.reshape(2,n,8,175,12).transpose(0,2,1,3,4).reshape(16,n,175,12)
   # Symbols retain equality only. One value per raw sample across channels.
   rng=np.random.default_rng(888800+i);H=[]
   for v in range(16):
    for j in (0,1):
     _,q=np.unique(A[v,:,j],axis=0,return_inverse=True)
     H.append(rng.permutation(n)[q])
   B=np.array(H,dtype='i2').reshape(16,2,n)
   for j,v in enumerate([*range(7),*range(8,15)]):
    assert np.array_equal(T[j,0,key[v]],T[j,1,key[v+1]])
    assert np.array_equal(np.equal.outer(T[j,0,key[v]],T[j,0,key[v]]),np.equal.outer(B[v+1,0],B[v+1,0]))
   # Copy into each window in its own slot order. Export no cross-window index.
   data={}
   for t in ['extra','ring','double']:
    E=list(zip([*range(7),*range(8,15)],[*range(1,8),*range(9,16)]))
    E+= [(0,1),(8,9)] if t=='extra'else [(7,0),(15,8)]
    if t=='double':
     E=[(j,j//4*4+(j+1)%4)for j in range(16)]
    edges=np.array(E,dtype='i2')
    table=np.stack([B[w,int(t=='extra'and num>=14)][key[[v,w]].argsort(1)]for num,(v,w)in enumerate(E)])
    for (v,w),p in zip(E,table):assert np.array_equal(p[0,key[v]],p[1,key[w]])
    data[t]=table;data[t+'E']=edges
   np.savez_compressed(out/('e%02d.npz'%i),**data)
   i+=1
 print('PASS',i,'extra packets and check of previous equality patterns')
if __name__=='__main__':run(_directory('STUDY_SCRATCH'),D)

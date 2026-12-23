"""Rebuild an adult code-disjoint holdout from the prior local Heartprint release."""
from pathlib import Path
import sys,hashlib,json,numpy as np,tempfile
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'study')]
import link,score,device
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def run(out):
 X=link.run(out)
 assert (out/'Eligible.json').read_bytes()==(D/'Eligible.json').read_bytes()
 G=json.loads((out/'Eligible.json').read_bytes())
 res=dict(device=device.name,systems=['beat','db3','acDCT','delay','sNormBeat'],boards=[])
 blocks=set()
 def combine(a):
  y=a[0];u=y.swapaxes(1,2)
  def sn(x):return (x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1e-15)
  return np.stack([*a,(sn(y)+sn(u).swapaxes(1,2))/2],1).round(10).astype('f4')
 for i,meta in enumerate(G['boards']):
  Z=X[f'x{i}'];assert digest(Z)==meta['sha']
  k=meta['k'];n=k+4
  ids=np.stack([np.random.default_rng(960100+(i//2)*16+v).permutation(n)for v in range(16)])
  if i==1:
   u,v=meta['slots']
   ids[8:]=np.where(ids[8:]==u,v,np.where(ids[8:]==v,u,ids[8:]))
  V=ids.argsort(1).astype('i2')
  F=[];part=set()
  for v in range(16):
   for r in ids[v]:
    w=np.array_split(Z[v//8,r,v%8//4],4)[v%4]
    key=digest(w);assert key not in part;part.add(key);blocks.add(key)
    F.append(score.feature(w)[0])
  cpu=[];gpu=[];gap=[]
  for t,fn in enumerate(['mat64','lone','ltwo','mat64']):
   l,h=np.split(np.stack([a[t]for a in F]),2)
   a=l@h.T if t in (0,3) else -np.sum(abs(l[:,None]-h)**t,axis=-1)
   b=device.mul(l,h.T,fn)*(1 if t in (0,3)else -1)
   gap.append(float(abs(a-b).max()));assert np.allclose(a,b,rtol=1e-11,atol=1e-11)
   for x,store in [(a,cpu),(b,gpu)]:store.append(x.reshape(8,n,8,n).transpose(0,2,1,3).reshape(64,n,n))
  values,ref=combine(gpu),combine(cpu)
  coord=V[:,:k];truth=np.zeros((64,n,n),bool)
  truth[np.arange(64).reshape(8,8,1),coord[:8,None],coord[None,8:]]=1
  hits=np.zeros(5,int);ties=hits.copy();R=[]
  for M,J,T in [(values,ref,truth),(values.swapaxes(2,3),ref.swapaxes(2,3),truth.swapaxes(1,2))]:
   r=device.ranks(M.reshape(-1,n)).reshape(M.shape)
   assert np.array_equal(r,np.argsort(np.argsort(-J,axis=-1,kind='stable'),axis=-1)+1)
   R.append(r.astype('u1'));hits+=((r==1)&T[:,None]).sum((0,2,3))
   ties+=((M==M.max(-1,keepdims=True)).sum(3)>1).sum((0,2))
  R=np.stack(R)
  if i==1:assert res['boards'][0]['r']==digest(R)
  if i==3:assert res['boards'][2]['v']==digest(V)
  np.savez_compressed(out/f'board{i}.npz',r=R,v=V)
  res['boards'].append(dict(k=k,lists=128*n*5,hits=hits.tolist(),ties=ties.tolist(),maxError=max(gap),r=digest(R),v=digest(V)))
 res.update(blocks=len(blocks),kernels=device.launched)
 (out/'Scored.json').write_text(json.dumps(res,indent=2))
 print(res)
if __name__=='__main__':
 try:
  for p,h in json.loads((D/'Lock.json').read_bytes()).items():assert hashlib.sha256((D/p).read_bytes()).hexdigest()==h
  with tempfile.TemporaryDirectory(dir=D.parent)as td:
   out=Path(td);run(out)
   if '--record'in sys.argv:
    for t in ['Scored.json','board0.npz','board1.npz','board2.npz','board3.npz']:
     assert not (D/t).exists()
     (out/t).replace(D/t)
   else:
    assert json.loads((out/'Scored.json').read_bytes())==json.loads((D/'Scored.json').read_bytes())
    print('PASS raw selections, scores, ranks and CUDA')
 finally:device.close()

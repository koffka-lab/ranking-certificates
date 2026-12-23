"""Exploratory stress beyond the plan. Accept the apparent ranking only on exact equality."""
import numpy as np,csv,sys,json,itertools
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import rule
def run():
 results=[]
 for i in range(128):
  with np.load(D/('r%03d.npz'%i))as f:R,V=f['r'],f['v']
  k=8 if i<64 else 16
  n=V.shape[1]
  L=np.stack([s[:,s[0].argsort()]for s in np.split(V,2)])
  B=rule.tables(R,L);m=V[[0,8],:k].T
  free=sorted(set(range(n))-set(m[:,1]))
  a,b,u,v=np.array([(*ab,*uv)for ab in itertools.combinations(range(k),2)for uv in itertools.permutations(free,2)]).T
  x,z=m[a,0]+1,m[b,0]+1
  delta=np.stack([(x.astype('i8')**p*(u-m[a,1])+z.astype('i8')**p*(v-m[b,1]))%31 for p in (1,2,3)])
  collision=np.logical_and.accumulate(delta==0,0)
  assert not collision[2].any()
  ix=np.flatnonzero(collision[0])
  A=np.repeat(m[None],len(ix)+1,0);j=np.arange(1,len(A))
  A[j,a[ix],1]=u[ix];A[j,b[ix],1]=v[ix]
  xx,yy=A.astype('i8').transpose(2,0,1)+1
  for p in range(1,4):
   sums=(xx**p*yy).sum(1)%31
   assert np.array_equal((sums[1:]-sums[0])%31,delta[p-1,ix])
  H,P=rule.orders(A,B)
  wrong=(H[1:]!=H[0]).any((1,2));wp=(P[1:]!=P[0]).any(1)
  for t in range(3):
   keep=collision[t,ix]
   results.append([i,n,len(a),5*(t+1),int(keep.sum()),int((keep&wrong).sum()),int((keep&wp).sum())])
 out=[]
 for n,b in itertools.product((30,20),(5,10,15)):
  z=np.array([x for x in results if x[1]==n and x[3]==b])
  trials,reported,wrong,pool=z[:,[2,4,5,6]].sum(0).tolist()
  out.append(dict(n=n,bits=b,trials=trials,reported=reported,wrong=wrong,poolwrong=pool,rosters=int((z[:,5]>0).sum())))
 return out
def intervals():
 rng=np.random.default_rng(944001)
 table=list(csv.DictReader((D/'Outcomes.csv').open()))
 result=[]
 for n in (30,20):
  diff=np.zeros((64,3,2))
  for r in table:
   w={'parity':-1/32,'moment':1}.get(r['policy'],0)
   if w and ((int(r['roster'])<64)==(n==30)):
    diff[int(r['roster'])%64,int(r['bits'])//5-1,int(r['tag']!='unchanged')]+=w*int(r['panel'])
  draw=rng.integers(0,64,size=(10000,64))
  diff[:,:,1]/=3
  samples=diff[draw].mean(1)*100
  ci=np.quantile(samples,[.025,.975],axis=0)
  for j in range(3):
   for a in (0,1):
    result.append(dict(n=n,bits=5*(j+1),altered=bool(a),pp=round(100*diff[:,j,a].mean(),3),interval=ci[:,j,a].round(3).tolist()))
 return result
if __name__=='__main__':
 obj=dict(two_replacements=run(),paired=intervals())
 f=D/'Stress.json'
 if '--record'in sys.argv:f.write_text(json.dumps(obj,indent=2))
 else:assert obj==json.loads(f.read_bytes())
 print(obj)

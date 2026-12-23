"""Matched exhaustive single-operation study. Simulation keys excluded from scheduler calls."""
import sys,hashlib,json,itertools
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'switch'),str(D.parent/'focus'),str(D.parent/'blind'),str(D.parent/'pair')]
import refine,seek,policy,rule,test
def lock():
 assert __debug__
 for f,h in json.loads((D/'Lock.json').read_bytes()).items():assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h,f
def data(j):
 meta=json.loads((D/'Scored.json').read_bytes())['boards'][j]
 with np.load(D/f'board{j}.npz')as f:R,V=f['r'],f['v']
 for a,x in [('r',R),('v',V)]:assert hashlib.sha256(x.tobytes()).hexdigest()==meta[a]
 k=meta['k'];n=k+4
 P=np.argsort((R[0].sum(1)+R[1].sum(1).transpose(0,2,1)).reshape(64,-1),kind='stable')
 L=np.stack([s[:,s[0].argsort()]for s in np.split(V,2)])
 changes=[(0,0,0)]+[(g,x,y)for g in (1,2)for x in range(k)for y in range(k,n)]+[(3,x,y)for x,y in itertools.combinations(range(k),2)]
 return R,V,k,P,L,changes
def case(j,num,src,rep):
 R,V,k,P,L,changes=src;n=k+4;typ,x,y=changes[num]
 seed=9630170+rep*2000+500*(j//2)+num
 rng=np.random.default_rng(seed)
 B=V[:,:k].copy()
 if typ==3:B[8:,[x,y]]=B[8:,[y,x]]
 if typ in (1,2):
  s=slice(0,8)if typ==1 else slice(8,16);B[s,x]=V[s,y]
 apparent=test.model.board(B,n);Y=apparent.copy()
 for t,e in enumerate(rng.permutation(64)[:7]):
  a,b=rng.choice(np.argwhere(apparent[e]==(t%2==0)));Y[e,a,b]=not Y[e,a,b]
 assert (Y!=apparent).sum()==7
 paid=test.Logged(Y);U=test.model.apparent(paid,P)
 assert np.array_equal(test.model.board(U,n),apparent)
 m=U[[0,8]].T;m=m[np.argsort(m[:,0])]
 A=rule.candidates(m,n);pairs,C=policy.render_edges(m,A,n)
 key=[test.canonical(a)for a in A].index(test.canonical(V[[0,8],:k].T))
 assert (key==0)==(typ==0)
 H,G=rule.orders(A,rule.tables(R,L));ref=np.r_[H[key].ravel(),G[key]]
 order=np.stack([rng.permutation(64)for _ in pairs])
 panel=rng.permutation(64)
 possible=np.flatnonzero(~C[:k,key])
 links=[possible[0],rng.choice(possible[1:]),rng.choice(possible)]
 flip=np.zeros((3,len(pairs),64),bool)
 for z,e in enumerate(links):
  flip[z,e,order[e,:7]if z<2 else rng.choice(64,7,replace=False)]=True
 masks=np.arange(195)%65;law=np.arange(195)//65
 def read(col,t):
  z=order[col,t];return ((panel[z]>=masks)&C[col,key])^flip[law,col,z],z
 record=dict(m=m,paid=paid.tr,pairs=pairs,panel=panel,order=order,flip=flip,typ=typ,key=key)
 methods=['splitChase','safe']
 for name in methods:
  if name=='splitChase':log,ok=seek.choose(k,195,C,read,name)
  else:log,ok=refine.choose(k,195,C,read,name)
  if name=='safe'and typ!=3:assert np.array_equal(log,record['splitChase'])
  assert ok[:,key].all() and ok[64::65].all()
  assert log.min()>=0 and log.max()<256
  actual=policy.outputs(ok,H,G)
  assert ((actual==2)|(actual==ref)).all()
  stats=np.stack([ok.sum(1),(actual[:,:1280]!=2).sum(1),(actual[:,1280:]!=2).sum(1)],1)
  record[name]=log;record[name+'Stats']=stats
 return {name:np.array(v,dtype=('i2'if name.endswith('Stats')else'u1'))for name,v in record.items()}
def run(out,start,workers):
 lock()
 for j in range(4):
  src=data(j);tasks=[(num,rep) for num,(typ,x,y)in enumerate(src[-1])for rep in range(8 if typ==3 else 1)]
  for i in range(start,len(tasks),workers):
   num,rep=tasks[i]
   record=case(j,num,src,rep)
   np.savez_compressed(out/f't{j}_{num:03d}_{rep}.npz',**record)
   if not start and i%(workers*12)==0:print('board',j,'case',i,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))

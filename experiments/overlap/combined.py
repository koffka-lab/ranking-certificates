from pathlib import Path
import sys,csv,itertools,numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import trials,ring,model
from engine import Paid
from whole import worlds,levels
def allwhole(p):
 data=[]
 for i in range(67):
  with np.load(p/('p%02d.npz'%i))as f:R,V,T=f['r'],f['v'],f['t'][1]
  rng=np.random.default_rng(895000+i)
  n=V.shape[1];k=n-4
  true,pooled=levels(V[None,:,:k],R)
  order=np.argsort((R[0].sum(1)+R[1].sum(1).transpose(0,2,1)).reshape(64,-1),kind='stable')
  for side in (0,8):
   for op in ('move','swap'):
    x=V[:,:k].copy();a=int(rng.integers(k))
    if op=='move':x[side:side+8,a]=V[side:side+8,int(rng.integers(k,n))]
    else:
     b=int(rng.choice([t for t in range(k)if t!=a]))
     x[side:side+8,[a,b]]=x[side:side+8,[b,a]]
    truth=model.board(x,n);Y=truth.copy()
    for j,e in enumerate(rng.permutation(64)[:7]):
     row,col=rng.choice(np.argwhere(truth[e]==(j%2==0)));Y[e,row,col]=not Y[e,row,col]
    B=Paid(Y);U=model.apparent(B,order)
    assert np.array_equal(model.board(U,n),truth)
    C=int((B.X>=0).sum());total,_=trials.shared(U,C)
    yield i,side,op,U,C,total,R,V,a

def decode(E,B,U,R):
 # Only the packet table, apparent slots and recognition ranks are inputs.
 k=U.shape[1];n=k+4
 links=[[]for _ in range(16)];missing=0
 for (u,v),(l,r)in zip(E,B):
  if not np.array_equal(np.sort(l),np.sort(r)):
   missing+=1;continue
  if len(np.unique(l))!=n:return None
  f=(l[:,None]==r).argmax(1)
  links[u].append((v,f));links[v].append((u,f.argsort()))
 if missing>1:return None
 P=np.full((16,n),-1,int)
 for root in (0,8):
  P[root]=np.arange(n);q=[root]
  for u in q:
   for v,f in links[u]:
    x=f[P[u]]
    if P[v,0]<0:P[v]=x;q.append(v)
    elif not np.array_equal(P[v],x):return None
 if (P<0).any():return None
 tags=np.take_along_axis(P.argsort(1),U,axis=1)
 Z=np.empty_like(P)
 for j in (0,8):
  group=np.sort(tags[j:j+8],axis=0)[3]
  if len(set(group))!=k:return None
  cols=np.r_[group,sorted(set(range(n))-set(group))]
  Z[j:j+8]=P[j:j+8,cols]
 y=Z[:,:k];d=np.argwhere(y!=U)
 if len(d):
  if len(d)>2 or len(set(d[:,0]))>1:return None
  if len(d)==2 and not np.array_equal(U[d[:,0],d[:,1]],y[d[:,0],d[:,1]][::-1]):return None
  A=y[None]
 else:A=worlds(Z)
 H,G=levels(A,R)
 return H,G,len(A),missing
def evaluate(E,B,U,R,H,G):
 ans=decode(E,B,U,R)
 assert ans is not None
 h,g,L,m=ans
 s=h.max(0)==h.min(0);t=g.max(0)==g.min(0)
 assert np.array_equal(H[0][s],h[0][s])and np.array_equal(G[0][t],g[0][t])
 return [L,m,int(s.all()),int(t.all()),int(s.sum()),int(t.sum())]
def run(out=D,p=D):
 table=[]
 for i in range(67):
  with np.load(p/('e%02d.npz'%i))as f:E=f['ringE'];T=f['ring']
  with np.load(p/('p%02d.npz'%i))as f:R=f['r'];V=f['v']
  k=V.shape[1]-4;H,G=levels(V[None,:,:k],R)
  for _,kind,rep,label,U,C,total,trace,N,V,F,key,v,a in trials.boardcase(i,p):
   for law,B in ring.cases(E,T,U,V,v,a,label):
    if law=='joint':continue
    z=evaluate(E,B,U,R,H,G)
    assert z[1]==(law=='single')
    table.append([kind,i,rep,'control'if label=='clean'else 'local',label,total,law,*z])
 refs=list(csv.DictReader((p/'Whole.csv').open()))
 for ref,(i,side,op,U,C,total,R,V,a) in zip(refs,allwhole(p),strict=True):
  with np.load(p/('e%02d.npz'%i))as f:E=f['ringE'];T=f['ring']
  k=V.shape[1]-4;H,G=levels(V[None,:,:k],R)
  B=T.copy();e=np.where(E[:,0]==side)[0].item();slot=V[side,a]
  B[e,0,slot]=B[e,0,(slot+1)%V.shape[1]]
  for law,t in [('intact',T),('single',B)]:
   z=evaluate(E,t,U,R,H,G)
   assert z[1]==(law=='single') and int(ref['paid'])==total
   assert [int(ref[x])for x in ('full','pooled','signs','pooledSigns')]==z[2:]
   table.append([ref['cohort'],i,side,'whole',op,total,law,*z])
 with (out/'Mixed.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow('cohort roster rep change attack paid law alternatives badEdges full pool signs pooledSigns'.split());w.writerows(table)
 for cat in ['control','local','whole']:
  a=np.array([r[7:]for r in table if r[3]==cat and r[6]=='single'])
  print(cat,len(a),a.sum(0),flush=True)
 assert len(table)==1432
if __name__=='__main__':run()

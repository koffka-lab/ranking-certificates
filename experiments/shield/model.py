"""The decision rule receives ranks, ordinary paid answers and an equality callback only."""
import numpy as np,sys,functools,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import collect,crosses
def board(V,n):
 T=np.zeros((64,n,n),bool)
 T[np.arange(64).reshape(8,8,1),V[:8,None],V[None,8:]]=1
 return T
def apparent(B,priority):
 k,_=collect(B,8,priority)
 W=crosses(B.X,8,k)
 assert W
 R={h:np.frombuffer(h,'u1').reshape(16,k).astype('i2')for h in W}
 while len(R)>1:
  a,b=list(R)[:2];n=B.X.shape[-1]
  i=tuple(np.argwhere((board(R[a],n)!=board(R[b],n))&(B.X<0))[0])
  bit=int(B.ask(i))
  for h in list(R):
   W[h]+=int(board(R[h],n)[i]!=bit)
   if W[h]>7:del R[h]
 assert len(R)==1
 return next(iter(R.values()))
def bit(i):return 1<<int(i)
def first(M):return (M&-M).bit_length()-1
@functools.lru_cache(None)
def structure(k):
 # hypotheses encode (view,person,other person or k+spare index)
 h=[(-1,-1,-1)]
 tests=[(side*k+a,j+8*side,(j^m)+8*side)for m in (1,2,4)for side in (0,1)for a in range(k)for j in range(8)if j<(j^m)]
 pieces=[[0]*k for _ in range(16)];centers={0:1}
 for v in range(16):
  for a in range(k):
   for b in [*range(k,k+4),*range(a+1,k)]:
    i=len(h);h.append((v,a,b));pieces[v][a]|=bit(i)
    if b<k:pieces[v][b]|=bit(i)
    centers[i]=bit(i) if b<k else (15<<(i-(b-k)))
 masks=[pieces[u][a%k]|pieces[v][a%k]for a,u,v in tests]
 return h,tests,masks,centers
def spares(U):
 k=U.shape[1]
 return np.array([sorted(set(range(k+4))-set(t))for t in U],dtype='i2')
def alternatives(U):
 k=U.shape[1];h=structure(k)[0];s=spares(U)
 A=np.broadcast_to(U,(len(h),*U.shape)).copy()
 v,a,b=np.array(h[1:]).T;i=np.arange(1,len(h))
 A[i,v,a]=np.hstack([U,s])[v,b]
 m=b<k;A[i[m],v[m],b[m]]=U[v[m],a[m]]
 return A
def orders(U,N):
 # Recompute changed cells only, keeping all 128 directed orders.
 k=U.shape[1];h=structure(k)[0];V=alternatives(U)
 def score(A,e):
  l=A[:,e//8];r=A[:,8+e%8]
  f=N[0,e][:,l].transpose(1,0,2);b=N[1,e][:,r].transpose(1,0,2)
  return np.array([(f==r[:,None]).sum(2),(b==l[:,None]).sum(2)],dtype='i2').transpose(1,0,2)
 base=np.stack([score(V[:1],e)[0]for e in range(64)])
 H=np.broadcast_to(base,(len(V),64,2,5)).copy()
 views=np.array(h)[:,0]
 for v in range(16):
  ix=np.flatnonzero(views==v);A=V[ix]
  for j in range(8):
   e=8*v+j if v<8 else j*8+v-8
   H[ix,e]=score(A,e)
 i,j=np.triu_indices(5,1)
 def signs(L):return np.ascontiguousarray(np.sign(L[...,i]-L[...,j]),dtype='i1')
 panel=signs(H);pool=signs(H.sum((1,2)))
 eq=[]
 for x in [panel,pool]:
  groups={};keys=[r.tobytes()for r in x]
  for a,b in enumerate(keys):groups[b]=groups.get(b,0)|bit(a)
  eq.append([groups[b]for b in keys])
 return eq,panel,pool
class Watch:
 def __init__(self,U,N):
  self.U=U;self.k=U.shape[1];self.h,self.tests,self.masks,self.centers=structure(self.k)
  self.extra=spares(U)
  self.eq,self.panel,self.pool=orders(U,N)
 def pair(self,t):
  g,v,w=self.tests[t];a=g%self.k
  return (v,int(self.U[v,a]),w,int(self.U[w,a]))
 def solve(self,policy,ask):
  h,tests,masks,centers=self.h,self.tests,self.masks,self.centers
  clean=live=(1<<len(h))-1
  used=[False]*len(tests);hist=[];seen=set();alert=set();repeat={};done=[None,None];rank=[None,None]
  pos=0
  while live:
   ref=first(live)
   for j in (0,1):
    if done[j]is None and not live&~self.eq[j][ref]:done[j]=len(hist);rank[j]=ref
   if done[0]!=None and done[1]!=None:break
   # Once the changed support is common, only spare identity can remain.
   if live&~centers[ref]==0:
    assert ref and h[ref][2]>=self.k
    v,a,b=h[ref];i=first(clean or live);b=h[i][2]
    r=repeat.get(i,0);repeat[i]=r+1
    w=[j for j in range(v//8*8,v//8*8+8)if j!=v][r]
    z=(v,int(self.extra[v,b-self.k]),w,int(self.U[w,a]));t=-i
    # A "different" reply contradicts spare i, a "same" reply contradicts all others.
    mask=live&~bit(i)
   else:
    if policy=='fixed':t=pos;pos+=1
    elif policy=='split':
     b=live.bit_count();best=0;t=None
     for j,d in enumerate(masks):
      if used[j]:continue
      u=(d&live).bit_count();w=min(u,b-u)
      if w>best:
       best=w;t=j
       if best==b//2:break
     assert t is not None
    else:
     assert policy=='focus'
     t=None
     if alert:
      t=next((j for j,(g,_,_)in enumerate(tests)if g in alert and not used[j]and live&masks[j] and live&~masks[j]),None)
     if t is None:
      while used[pos]or not (live&masks[pos] and live&~masks[pos]):pos+=1
      t=pos
    z=self.pair(t);used[t]=True;mask=masks[t]
   assert z not in seen and z[2:]+z[:2]not in seen
   seen.add(z);diff=int(not ask(z));hist.append((t,diff))
   if diff and t>=0:alert.add(tests[t][0])
   ok=mask if diff else ~mask
   live=(live&ok)|clean;clean&=ok
   assert len(hist)<=len(tests)+9
  assert live
  return hist,done,rank,seen

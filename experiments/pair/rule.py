"""Decision and aggregate calculations. No source identities or simulation key enter this file."""
import numpy as np,itertools
def candidates(m,n):
 # m: pairs of zero-based positions in the first view on each side
 k=len(m);s=n-k
 A=np.repeat(m[None],1+2*k*s+k*(k-1)//2,axis=0);row=1
 for side in (0,1):
  free=sorted(set(range(n))-set(m[:,side]))
  assert len(free)==s
  for i in range(k):
   A[row:row+s,i,side]=free
   row+=s
 for i,j in itertools.combinations(range(k),2):
  A[row,[i,j],1]=m[[j,i],1];row+=1
 assert row==len(A)
 return A
def tables(R,groups):
 # Use within-side record membership only. No row order shared across sides.
 n=R.shape[-1]
 idx=groups[0,np.arange(64)//8];jdx=groups[1,np.arange(64)%8]
 assert np.array_equal(idx[0],np.arange(n))and np.array_equal(jdx[0],np.arange(n))
 lookup=np.stack([R[0],R[1].swapaxes(-1,-2)],1).transpose(0,3,4,1,2)
 B=lookup[np.arange(64)[:,None,None],idx[:,:,None],jdx[:,None,:]]
 return (B==1).transpose(1,2,0,3,4).reshape(n,n,128,5).astype('i2')
def orders(A,B):
 H=B[A[0,:,0],A[0,:,1]].sum(0,dtype='i2')
 L=np.broadcast_to(H,(len(A),128,5)).copy()
 # Only altered pairs need scoring.
 i,j=np.where((A!=A[0]).any(2))
 np.add.at(L,i,B[A[i,j,0],A[i,j,1]]-B[A[0,j,0],A[0,j,1]])
 a,b=np.triu_indices(5,1)
 delta=L[:,:,a]-L[:,:,b]
 return np.sign(delta).astype('i1'),np.sign(delta.sum(1)).astype('i1')
def codes(A,n,mask):
 x,y=A[:,:,0].astype('i8')+1,A[:,:,1].astype('i8')+1
 T=[((x**j*y).sum(1)%31)for j in (1,2,3)]
 moments=T[0]+32*T[1]+1024*T[2]
 add=(x+y).sum(1)%31
 member=np.zeros(len(A),dtype='i8')
 for j in range(15):member|=(A[:,:,j%2]==j//2).any(1).astype('i8')<<j
 rand=np.bitwise_xor.reduce(mask[:,x-1,y-1],axis=2)
 return moments,add,member,rand
def keep(cov,original,b):
 return (cov&((1<<b)-1))==(int(original)&((1<<b)-1))
def groups(A,H,P):
 # Cache each distinct ranking as an integer. Retain complete weak orders including ties.
 def ids(x):
  return np.unique(np.ascontiguousarray(x.reshape(len(A),-1)).view('V%d'%x[0].size).reshape(-1),return_inverse=True)[1]
 return ids(H),ids(P)
def decision(ok,h,p):
 i=np.flatnonzero(ok)
 if not len(i):return -1,-1,0
 def choose(z):return int(z[i[0]])if (z[i]==z[i[0]]).all()else -1
 return choose(h),choose(p),len(i)
def words(b):
 # Shortened binary Hamming code. One indexed positions; powers of two are parity.
 r=0
 while 2**r<1+b+r:r+=1
 t=b+r
 data=[i for i in range(1,t+1)if i&(i-1)]
 assert len(data)==b
 z=np.arange(2**b,dtype='i8');w=z*0;sy=z*0
 for k,i in enumerate(data):
  bit=(z>>k)&1;w+=bit<<(i-1);sy^=bit*i
 for j in range(r):w+=((sy>>j)&1)<<((1<<j)-1)
 return w,t,data
def recover(w,data,t):
 w=np.asarray(w,dtype='i8');s=np.zeros_like(w)
 for i in range(1,t+1):s^=((w>>(i-1))&1)*i
 assert (s<=t).all()
 a=w^((s>0).astype('i8')<<np.maximum(0,s-1));y=np.zeros_like(w)
 for k,i in enumerate(data):y+=((a>>(i-1))&1)<<k
 return y
def check_words():
 # Exhaustive over payloads, no damage + each possible bit position.
 out={}
 for b in (5,10,15):
  w,t,data=words(b);values=np.arange(len(w))
  for j in range(t+1):
   z=w if j==t else w^(1<<j)
   assert np.array_equal(recover(z,data,t),values)
  out[str(b)]=dict(bits=t,payloads=len(w),tests=len(w)*(t+1))
 return out
def solve(m,n,token):
 # Recover one replacement or transposition directly, given the three retained totals.
 # A dummy index of zero represents replacing an unmatched right-side record.
 token=int(token);a={int(x)+1:int(y)+1 for x,y in m}
 dif=[((token//(32**j))%32-sum(x**(j+1)*y for x,y in a.items()))%31 for j in range(3)]
 if any(dif):
  u,v,w=dif
  if not u:return None
  inv=pow(u,-1,31);s=v*inv%31;p=(s*s-w*inv)%31
  roots=[r for r in range(n+1)if (r*r-s*r+p)%31==0]
  if len(roots)!=2:return None
  x,z=roots
  if x==0:
   if z not in a:return None
   a[z]=(a[z]+u*pow(z,-1,31))%31
  else:
   l,r=a.pop(x,0),a.pop(z,0)
   if r:a[x]=r
   if l:a[z]=l
 if len(a)!=len(m)or len(set(a.values()))!=len(m)or not all(1<=y<=n for y in a.values()):return None
 if any(sum(x**(j+1)*y for x,y in a.items())%31!=(token//(32**j))%32 for j in range(3)):return None
 return tuple(sorted((x-1,y-1)for x,y in a.items()))

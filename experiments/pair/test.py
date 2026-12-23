"""Generate paired observations, simulate review and evaluate each retention policy."""
from pathlib import Path
import sys,json,hashlib,csv,time,itertools
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D));import rule
sys.path.insert(0,str(D.parent/'shield'))
from engine import Paid
import model
class Logged(Paid):
 def __init__(self,bits):
  super().__init__(bits);self.tr=[]
 def ask(self,z):
  new=self.X[z]<0;bit=super().ask(z)
  if new:self.tr.append(tuple(map(int,z))+(int(bit),))
  return bit
def same(U,L):
 # The two channels agree on whole tracks, even when assigned to a wrong identity.
 q,k=U.shape;seq=[];used=set()
 inv=L.argsort(2).reshape(16,-1)
 for step in (1,2,4):
  for s in (0,8):
   for a in range(k):
    for v in range(s,s+8):
     w=v^step
     if v>=w:continue
     j=(v,int(U[v,a]),w,int(U[w,a]))
     assert j not in used;used.add(j);seq.append(j)
 for v,w in itertools.combinations(range(8),2):
  for a in range(k):
   j=(v,int(U[v,a]),w,int(U[w,a]))
   if j not in used:used.add(j);seq.append(j)
   if len(seq)==24*k+9:
    assert all(inv[v,x]==inv[w,y]for v,x,w,y in seq)
    return [j+(1,)for j in seq]
 raise AssertionError
def simulate(R,V,k,i):
 n=R.shape[-1]
 rng=np.random.default_rng(942000+i)
 P=np.argsort((R[0].sum(1)+R[1].sum(1).transpose(0,2,1)).reshape(64,-1),kind='stable')
 L=np.stack([s[:,s[0].argsort()]for s in np.split(V,2)])
 for tag in ['unchanged','left','right','swap']:
  B=V[:,:k].copy()
  if tag=='swap':
   a,b=rng.choice(k,2,replace=False);B[8:,[a,b]]=B[8:,[b,a]]
  elif tag!='unchanged':
   s=0 if tag=='left'else 8;a=int(rng.integers(k));b=int(rng.integers(k,n))
   B[s:s+8,a]=V[s:s+8,b]
  true=model.board(B,n);Y=true.copy()
  for j,e in enumerate(rng.permutation(64)[:7]):
   a,b=rng.choice(np.argwhere(true[e]==(j%2==0)));Y[e,a,b]=not Y[e,a,b]
  assert np.count_nonzero(true!=Y)==7
  paid=Logged(Y);U=model.apparent(paid,P)
  assert np.array_equal(model.board(U,n),true)
  tr=paid.tr;sg=same(U,L)
  assert len(tr)==np.count_nonzero(paid.X>=0)
  m=np.stack([U[0],U[8]],1)
  assert np.array_equal(np.vstack([L[z][:,m[:,z]]for z in range(2)]),U)
  yield tag,L,m,tr,sg
def canonical(A):return tuple(sorted((int(x),int(y))for x,y in A))
def save(p,rows):
 with p.open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run(out=D,base=D):
 start=time.time();meta=json.loads((base/'GPU.json').read_bytes())
 rows=[];details=[];protected=rule.check_words();stored=[];proof=[];allcases=0
 for i,props in enumerate(meta['rosters']):
  with np.load(base/('r%03d.npz'%i))as f:R,V=f['r'],f['v']
  k=props['k'];n=props['n'];s=n-k;design=props['name']
  for a,r in [('r',R),('v',V)]:assert hashlib.sha256(r.tobytes()).hexdigest()==props[a]
  mask=np.random.default_rng(943000+i).integers(0,2**15,(32,n,n),dtype=np.uint16)
  # Intake aggregates computed before the corruption loop. No scores are used to select them.
  primary=V[[0,8],:k].T
  prior=rule.codes(primary[None],n,mask);truth=canonical(primary)
  for tag,L,m,cross,same in simulate(R,V,k,i):
   total=len(cross)+len(same)
   B=rule.tables(R,L)
   A=rule.candidates(m,n)
   H,P=rule.orders(A,B)
   h,p=rule.groups(A,H,P)
   keys=[canonical(a)for a in A]
   assert len(set(keys))==len(A)==1+2*k*s+k*(k-1)//2
   key=keys.index(truth);assert (key==0)==(tag=='unchanged')
   c=rule.codes(A,n,mask);T=c[0]
   assert np.all(T[1:]%32!=T[0]%32)and len(set(T))==len(A)
   assert rule.solve(m,n,T[key])==truth
   assert all(np.array_equal(x[...,key],y[...,0])for x,y in zip(c,prior))
   allcases+=len(A)
   # Clique with one fixed endpoint, the other free to use any of the s+1 possible positions.
   q=np.array([len(set(h[np.r_[0,1+j*s:1+(j+1)*s]]))for j in range(2*k)])
   distances=[len(np.unique(T%2**b))for b in (5,10,15)]
   proof.append(dict(roster=i,design=design,tag=tag,C=len(cross),checks=len(same),paid=total,candidates=len(A),reference=key,maxClique=int(q.max()),minClique=int(q.min()),distinctPanel=len(set(h)),distinctPool=len(set(p)),part5=distances[0],part10=distances[1],part15=distances[2],panelChanged=int(h[0]!=h[key]),poolChanged=int(p[0]!=p[key]),strictFlip=int(((H[0]*H[key])<0).any()),directions=int((H[0]!=H[key]).any(1).sum())))
   # Store cross-channel replies compressed, without any source-record names.
   trace=np.array(cross,dtype='u1').tobytes()+np.array(same,dtype='u1').tobytes()
   stored.append(np.frombuffer(trace,dtype='u1'))
   details.append([i,tag,len(cross),len(same),list(map(list,keys[0])),int(T[key]),hashlib.sha256(trace).hexdigest(),hashlib.sha256(T.tobytes()+H.tobytes()+P.tobytes()).hexdigest()])
   def put(label,bits,ok,repeat=0):
    a,g,count=rule.decision(ok,h,p)
    rows.append(dict(roster=i,design=design,tag=tag,policy=label,bits=bits,mask=repeat,paid=total,live=count,panel=int(a!=-1),wrong=int(a!=-1 and a!=h[key]),pool=int(g!=-1),poolwrong=int(g!=-1 and g!=p[key])))
    if label not in ['intakeWrong','agreement']:
     assert (a==-1 or a==h[key])and(g==-1 or g==p[key])
   ix=np.arange(len(h))
   put('agreement',0,ix==0);put('envelope',0,ix>=0)
   put('marginal',5,c[1]==prior[1][0])
   put('reject',5,(ix==0)&rule.keep(T,prior[0][0],5))
   for bits in (5,10,15):
    put('moment',bits,rule.keep(T,prior[0][0],bits))
    put('membership',bits,rule.keep(c[2],prior[2][0],bits))
    put('intakeWrong',bits,rule.keep(T,T[0],bits))
    for j in range(32):put('parity',bits,rule.keep(c[3][j],prior[3][j,0],bits),j)
  if i%16==0:print(i,len(rows),round(time.time()-start,2),flush=True)
 save(out/'Outcomes.csv',rows);save(out/'Trials.csv',proof)
 (out/'Ledger.json').write_text(json.dumps(details,separators=(',',':')))
 (out/'Storage.json').write_text(json.dumps(protected,indent=2))
 np.savez_compressed(out/'Paid.npz',**{str(i):a for i,a in enumerate(stored)})
 print('PASS',len(proof),len(rows),allcases,protected,flush=True)
if __name__=='__main__':run()

# Compatibility correction: two board calls now specify eight views, as in audit.py.
"""Blind paired budget paths. Simulator constructs persistent replies. No code or signal goes to the auditor."""
import os,sys,hashlib,json,csv,itertools,collections
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import engine as eng, policy23 as pol, oracle23 as ora, independent as ind, margin
from enroll import sha
ab=np.triu_indices(4,1)
def order(H):
 def s(h):return np.sign(h[...,ab[0]]-h[...,ab[1]]).astype('i1').tobytes()
 return s(H),s(H.sum(0))
def score(t,N):
 return order(np.stack([(x[:,None]*(n==1)).sum((2,3)) for x,n in zip((t,t.swapaxes(1,2)),N)],axis=1).reshape(-1,4))
def faults(roster,T,pri):
 rng=np.random.default_rng(41641+roster);q=8
 for rep in range(16):
  for law in ('spread','one'):
   p=rng.permutation(64);xs=[]
   for i in range(7):
    e=p[0] if law=='one'else p[i]
    while True:
     x,y=rng.choice(np.argwhere(T[e]==(i%2)))
     if (e,x,y)not in xs:break
    xs.append((e,x,y))
   yield law,xs
  v=int(rng.integers(q));x=rng.choice(np.flatnonzero(T[8*v].any(1)))
  yield 'linked',[(8*v+j,x,T[8*v+j,x].argmax()) for j in rng.permutation(8)[:7]]
  j=int(rng.integers(q));m=rng.choice(np.flatnonzero(T[j].any(0)))
  spare=np.flatnonzero(~T[j].any(0));rows=np.array([T[e,:,m].argmax()for e in range(j,64,8)])
  cost=pri[np.arange(j,64,8),rows][:,spare]
  z=spare[cost.sum(0).argmin()]
  xs=[(8*h+j,rows[h],v)for h in rng.permutation(8) for v in (z,m)]
  yield 'redirect',xs[:7]
  yield 'deny8',xs[1::2]
  yield 'move16',xs
 for side in (0,1):
  edges=np.arange(0,64,8) if side else np.arange(8)
  X=T[edges];U=pri[edges]
  if side:X=X.transpose(0,2,1);U=U.transpose(0,2,1)
  real=np.flatnonzero(X[0].any(1));extra=np.flatnonzero(~X[0].any(1))
  for d in (2,3):
   for a in real:
    b=X[:,a].argmax(1)
    for more in itertools.combinations(extra,d):
     ss=(a,*more)
     first=[min(ss,key=lambda t:(U[j,t,b[j]],t)) for j in range(8)]
     if set(first)!=set(ss):continue
     yield 'target'+str(d+1),[(e,b[j],u)if side else(e,u,b[j]) for j,(e,u)in enumerate(zip(edges,first))if u!=a]
def blind(B,N,P):
 k,_=eng.collect(B,8,P);base=B.X.copy();C=int((base>=0).sum())
 W=eng.crosses(base,8,k) if 0<k<min(base.shape[1:]) else {}
 rec={'k':k,'C':C,'count':len(W)}
 if not W:return rec,base,None
 keys=list(W);Ts=[ind.board(h.hex(),8,k,base.shape)for h in keys]
 S=[score(t,N)for t in Ts];out=pol.labels(x[0]for x in S)
 s=[8-W[h]for h in keys]
 same=np.logical_and.reduce(Ts)
 diffs=[t&~same for t in Ts]
 y=[int((x&(base==1)).sum())for x in diffs]
 cells=[[tuple(z)for z in np.argwhere(x&(base<0))]for x in diffs]
 u=list(map(len,cells));A,spec=pol.adaptive(s,u,y,out);plan=pol.fixed(s,u,out);F=sum(plan)
 assert (A,F)==ora.exact(s,u,out)
 if A:assert ora.installed_plan_depth(tuple(s),tuple(u),out,cells,spec,pol.next_slot)==A
 seq=[(i,v) for i,m in enumerate(plan)for v in cells[i][:m]]
 rec.update(A=A,F=F,outputs=len(set(out)))
 histories={};probes={};stop=None
 for policy in ('adaptive','fixed','cut'):
  B.X[:]=base;r=s.copy();yes=0;available=[e.copy() for e in cells]
  audit=[];path=[];stopped=None
  remain=iter(map(tuple,np.argwhere(base<0)))
  for t in range(11):
   live=[i for i,wt in enumerate(r)if wt]
   assert live
   pick=min(live,key=lambda i:(-r[i],keys[i]))
   decisions=tuple(S[pick][j]if len({S[i][j]for i in live})==1 else None for j in (0,1))
   audit.append((decisions,S[pick]))
   if stopped is None and decisions[0]is not None:
    stopped=t
    if policy=='adaptive':stop=(B.X.copy(),np.frombuffer(keys[pick],'u1').reshape(16,k))
   if t==10:break
   if stopped is None:
    if policy=='fixed':i,z=seq[t]
    elif policy=='adaptive':
     i=pol.next_slot(r,out,available,spec,yes);z=available[i].pop(0)
    else:
     candidates=[(-sum(out[j]!=out[i]for j in live),available[i][0],i)for i in live if available[i]]
     _,z,i=min(candidates);available[i].pop(0)
    assert B.X[z]<0
   else:
    z=next(remain)
    while B.X[z]>=0:z=next(remain)
   b=int(B.ask(z));path.append([*map(int,z),b])
   if policy=='adaptive'and stopped is None:yes+=int(b and i==spec[0])
   r=[max(0,v-int(m[z]!=b))for m,v in zip(Ts,r)]
  assert int((B.X>=0).sum())==C+10
  if policy!='cut':assert stopped is not None and stopped<=(A if policy=='adaptive'else F)
  histories[policy]=audit;probes[policy]=path
 h=(base==1).sum((1,2));cross=np.arange(64)%8==0;cross[:8]=True
 other=min(int(np.where(cross,abs(h-j),np.maximum(h-j,0)).sum())for j in range(1,min(base.shape[1:]))if j!=k)
 rec.update(bound=other)
 if other>8:
  Z,X=stop
  _,counts,ex=margin.diagnose(Z,X,tuple(n.argmin(3)for n in N),'panel')
  rec.update(amb=int(counts['direction']>0),dirs=counts['direction'],strict=counts['reversal'],pool=int(counts['samePool']>0),poolrev=int(counts['sameRev']>0))
 return rec,base,(W,histories,probes)
def validate(rec,base,info,N,Y,inside):
 mask=base>=0
 if inside:
  assert info is not None and rec['k']==ind.infer(mask,Y,8)
  assert ind.search(mask,Y,rec['k'],8)=={h.hex():v for h,v in info[0].items()}
 if not info:return
 W,H,paths=info
 # Recalculate using nominations and slot coordinates, independently of hit masks.
 M=[];R=[]
 for key in W:
  u=np.frombuffer(key,'u1').reshape(16,-1)
  x=np.repeat(u[:8],8,0);y=np.tile(u[8:],(8,1))
  Q=[]
  for n,i,j in zip(N,(x,y),(y,x)):Q.append((np.take_along_axis(n.argmin(3),i[:,None],2)==j[:,None]).sum(2))
  R.append(order(np.stack(Q,1).reshape(-1,4)))
  M.append(ind.board(key.hex(),8,rec['k'],Y.shape))
 for label,path in paths.items():
  use=mask.copy()
  for t,(decision,point)in enumerate(H[label]):
   costs=[int(((v!=Y)&use).sum())for v in M]
   chosen=min(range(len(W)),key=lambda i:(costs[i],list(W)[i]))
   assert costs[chosen]<8 and R[chosen]==point and int(use.sum())==rec['C']+t
   for j in (0,1):
    group={x[j]for x,c in zip(R,costs)if c<=7}
    assert (point[j]if len(group)==1 else None)==decision[j]
   if t<10:
    e,x,y,b=path[t];assert not use[e,x,y] and Y[e,x,y]==b
    use[e,x,y]=True
def run():
 stats=json.loads((D/'Measured.json').read_bytes())
 for f,h in json.loads((D/'Lock.json').read_bytes()).items():assert sha(D/f)==h,f
 allrows=[];traces=[];budget=[]
 for ri,meta in enumerate(stats['cohorts']):
  fname=D/('panel%d.npz'%ri);assert sha(fname)==meta['sha']
  with np.load(fname) as z:T=z['truth'];N=(z['left'],z['right'])
  ref=score(T,N)
  pri=N[0].sum(1)+N[1].sum(1).transpose(0,2,1)
  P=[np.argsort(f.ravel(),kind='stable').tolist()for f in pri]
  for idx,(law,cells)in enumerate(faults(ri,T,pri)):
   Y=T.copy()
   for z in cells:Y[z]=not T[z]
   assert (T!=Y).sum()==len(cells)
   inside=len(cells)<=7
   rec,base,info=blind(eng.Paid(Y),N,P)
   validate(rec,base,info,N,Y,inside)
   row=dict(roster=ri,case=idx,tier='strict'if ri<2 else 'linked',design='target' if law.startswith('target')else ('ordinary'if inside else law),law=law,errors=len(cells),**rec)
   allrows.append(row)
   traces.append(dict(cells=[list(map(int,z))for z in cells],paid=np.packbits(base>=0).tobytes().hex(),paths=info[2]if info else {}))
   for policy in ('adaptive','fixed','cut'):
    end=None
    for t in range(11):
     result,point=info[1][policy][t]if info else ((None,None),(None,None))
     def mark(z,j):return 'hold'if z is None else ('ok'if z==ref[j] else 'wrong')
     a,b,c,d=mark(result[0],0),mark(result[1],1),mark(point[0],0),mark(point[1],1)
     if a!='hold'and end is None:end=t
     if inside:assert a!='wrong'and b!='wrong'
     budget.append(dict(roster=ri,case=idx,design=row['design'],tier=row['tier'],policy=policy,t=t,C=row['C'],paid=row['C']+t if info else row['C'],panel=a,pool=b,point=c,pointPool=d))
    row[policy]=end
  print(ri,len(allrows),flush=True)
 for f,rows in [('Cases',allrows),('Budgets',budget)]:
  with open(f+'.csv','w',newline='')as h:
   w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
 Path('Paths.json').write_text(json.dumps(traces,separators=(',',':')))
if __name__=='__main__':run()

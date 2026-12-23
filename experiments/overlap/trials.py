"""Common two-source faults and uniform budgets. Only guard.py receives the observed decision problem."""
import itertools,sys,hashlib,csv,time,json
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import acquire,guard
import model
def shared(U,C):
 # Recording answers follow the apparent board even after a substitution.
 k=U.shape[1];S=np.hstack([U,model.spares(U)]).argsort(1)
 hist=[];used=set()
 for g,v,w in model.structure(k)[1]:
  a=g%k;q=(v,int(U[v,a]),w,int(U[w,a]))
  assert q not in used and S[v,q[1]]==S[w,q[3]]
  used.add(q);hist.append((*q,1))
 for v,w in itertools.combinations(range(8),2):
  for a in range(k):
   q=(v,int(U[v,a]),w,int(U[w,a]))
   if q in used:continue
   hist.append((*q,int(S[v,q[1]]==S[w,q[3]])));used.add(q)
   if len(hist)==24*k+9:
    assert len(used)==len(hist)and all(t[-1]for t in hist)
    return C+len(hist),hashlib.sha256(json.dumps(hist).encode()).hexdigest()
 raise AssertionError
def variants(F,U,V,v,a,kind):
 # v and a are the scheduled view and original person in the simulator.
 z=V.argsort(1);k=U.shape[1]
 actual=np.take_along_axis(z,U,axis=1)
 col=np.where(np.sort(actual,axis=0)[7]==a)[0].item()
 x=U[v,col];y=V[v,a]
 assert bool(x==y)==(kind=='clean')
 yield 'intact',F
 j=guard.cuts.index(v if v%8!=7 else v-1)
 side=int(v%8==7);w=v+1 if side==0 else v-1
 corrupt=F.copy();new=F[j,1-side,U[w,col]]
 if new==F[j,side,x]:
  new=next((b for b in F[j,side]if b!=new),len(z[0]))
 corrupt[j,side,x]=new;assert np.sum(corrupt!=F)==1
 yield 'single',corrupt
 if kind!='clean':
  joint=F.copy()
  for j,d in enumerate(guard.cuts):
   if v in [d,d+1]:joint[j,v-d,[x,y]]=joint[j,v-d,[y,x]]
  yield 'joint',joint
def outcome(H,P,L,key):
 i,dirs,bits,pool=guard.decide(H,P,L)
 if i is None:return [-1,0,0,0,0,0,0,0,0]
 correct=(H[key]==H[i]);good=correct.all(-1).reshape(-1)
 return [int(i),int(L.sum()),int(dirs.all()),int(dirs.all() and not good.all()),int(pool.all()),int(pool.all() and np.any(P[key]!=P[i])),int(dirs.sum()),int((dirs&~good).sum()),int(bits.sum())]
def boardcase(i,base=D):
 with np.load(base/('p%02d.npz'%i))as f:R,V,F=f['r'],f['v'],f['t']
 N=R.argmin(-1);kind='gait'if i<3 else 'ecg'
 for rep in range(16 if i<3 else 1):
  for label,U,C,v,a in acquire.generate(i,R,V,rep):
   key,z=acquire.context(V,U)
   total,trace=shared(U,C)
   yield i,kind,rep,label,U,C,total,trace,N,V,F,key,v,a
def run(out=D,base=D):
 rows=[];begin=time.time();checks=[];nalt=0
 for i in range(67):
  for i,kind,rep,label,U,C,total,trace,N,V,F,key,v,a in boardcase(i,base):
   edges=guard.maps(U);eq,H,P=model.orders(U,N);n=len(H);nalt+=n-1
   allv=np.ones(n,bool);old=np.arange(n)==0
   def record(test,width,error,L):
    rows.append([kind,i,rep,label,v,C,total,width,error,test,*outcome(H,P,L,key)])
   record('shared',0,'absent',old)
   record('envelope',0,'absent',allv)
   item=[i,rep,label,C,total,trace,int(key),v,a,[]]
   for width,T in enumerate(F,1):
    for law,obs in variants(T,U,V,v,a,label):
     active,cost=guard.costs(edges,obs)
     assert len(cost)==n and np.all(cost>=active)
     if law!='joint':assert cost[key]<=1
     record('strict',width,law,cost==0)
     record('returners',width,law,active<=1)
     record('complete',width,law,cost<=1)
     if law!='joint':
      for r in rows[-2:]:assert r[-6]==r[-4]==r[-2]==0
     item[-1].append([width,law,int(cost[key]),hashlib.sha256(np.stack([active,cost]).tobytes()).hexdigest()])
   checks.append(item)
  if i%10==0:print(i,len(rows),round(time.time()-begin,1),flush=True)
 with (out/'Results.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow('cohort roster rep attack view C paid width law rule chosen live full wrong pooled poolWrong directed errors bits'.split());w.writerows(rows)
 (out/'Records.json').write_text(json.dumps(checks,separators=(',',':')))
 print('PASS',len(checks),'trials,',nalt,'rivals,',len(rows),'outcomes',flush=True)
if __name__=='__main__':run()

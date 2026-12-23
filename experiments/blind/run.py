"""Create paid simulations and evaluate all regimes on the same frozen boards."""
from pathlib import Path
import sys,time,itertools,json,hashlib,csv,numpy as np
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'pair')]
import policy,rule,test
policies=['original','fixed','split','locate']
def check_distance(k,C,h):
 # Full output must differ for each necessary pair. Verify directed link differences exactly.
 w=np.r_[np.full(9*k,15),np.zeros(k*(k-1))].astype('i4')
 changed=C.T
 count=(changed*w)@(~C).astype('i4')
 distinct=h[:,None]!=h[None,:];distinct[0]=False
 assert np.min(count[distinct])>=15
 req=0
 for i in range(k):
  peers=np.flatnonzero(C[i]&~C[:k][np.arange(k)!=i].any(0))
  assert len(peers)==8
  if len(set(h[peers]))>=2:req+=1
 return req
def record(rows,i,kind,tag,paid,policyname,out,gold,live):
 same=(out==gold);valid=out!=2
 for j in range(len(out)):
  f=valid[j,:1280];p=valid[j,1280:]
  a=int(f.sum());b=int(p.sum())
  rows.append([i,kind,tag,j//65,j%65,paid,policyname,int(live[j]),int(a==1280),int(a==1280 and not same[j,:1280].all()),int(b==10),int(b==10 and not same[j,1280:].all()),a,int((f&~same[j,:1280]).sum()),b,int((p&~same[j,1280:]).sum())])
def run(out=D):
 start=time.time();rows=[];audit=[];proof=[];master=json.loads((D/'Scored.json').read_bytes())
 for i,rec in enumerate(master['boards']):
  k=rec['k'];n=k+4;B=24*k+9
  with np.load(D/('u%02d.npz'%i))as f:R,V=f['r'],f['v']
  for name,a in [('v',V),('r',R)]:assert hashlib.sha256(a.tobytes()).hexdigest()==rec[name]
  archive={}
  for case,(tag,L,m,tr,same)in enumerate(test.simulate(R,V,k,5000+i)):
   m=m[np.argsort(m[:,0])]
   A=rule.candidates(m,n);pairs,C=policy.render_edges(m,A,n)
   H,G=rule.orders(A,rule.tables(R,L));h,g=rule.groups(A,H,G)
   truth=test.canonical(V[[0,8],:k].T)
   key=[test.canonical(x)for x in A].index(truth)
   assert (key==0)==(case==0)
   assert np.array_equal(C[:,key][:k],np.array([tuple(z)not in truth for z in m]))
   witnesses=check_distance(k,C,h)
   # A late register of three sums computed from A can only select A.
   x,y=A.astype('i8').transpose(2,0,1)+1
   code=sum(((x**j*y).sum(1)%31)*32**(j-1)for j in range(1,4))
   assert (code==code[0]).sum()==1
   gold=np.r_[H[key].ravel(),G[key]];Q=130
   rng=np.random.default_rng(955010+4*i+case)
   order=np.stack([rng.permutation(64)for _ in pairs])
   panels=rng.permutation(64)
   flip=np.zeros((2,len(C),64),bool)
   flip[0,rng.choice(k,7,replace=False),rng.choice(64,7,replace=False)]=True
   e=np.flatnonzero(~C[:k,key])[0]
   flip[1,e,order[e,:7]]=True
   cut=np.arange(Q)%65;pattern=np.arange(Q)//65
   def read(col,j):
    z=order[col,j]
    return ((panels[z]>=cut)&C[col,key])^flip[pattern,col,z],z
   paid=len(tr)+len(same)
   assert len(same)==B
   for name,ok in [('late',np.arange(len(A))==0),('envelope',np.ones(len(A),bool))]:
    keep=np.broadcast_to(ok,(Q,len(A)))
    record(rows,i,rec['kind'],tag,paid,name,policy.outputs(keep,H,G),gold,keep.sum(1))
   archive[f'{case}_cross']=np.array(tr,'u1')
   archive[f'{case}_inside']=np.array(same,'u1')
   archive[f'{case}_base']=m
   archive[f'{case}_pairs']=pairs
   archive[f'{case}_order']=order.astype('u1')
   archive[f'{case}_mask']=panels.astype('u1')
   archive[f'{case}_flip']=flip
   for name in policies:
    log,ok,naive=policy.schedule(k,Q,C,read,name)
    assert ok[:,key].all() and ok[64].all()and ok[-1].all()
    assert log.min()>=0 and log.max()<=255
    archive[f'{case}_{name}']=log.astype('u1')
    result=policy.outputs(ok,H,G)
    assert ((result==2)|(result==gold)).all()
    record(rows,i,rec['kind'],tag,paid,name,result,gold,ok.sum(1))
    if name=='locate':
     if case:assert (ok[[0,65]].sum(1)==1).all()
     record(rows,i,rec['kind'],tag,paid,'trust',policy.outputs(naive,H,G),gold,naive.sum(1))
   audit.append(dict(i=i,kind=rec['kind'],tag=tag,k=k,C=len(tr),B=B,paid=paid,key=key,worlds=len(A),fullChanges=int(h[0]!=h[key]),poolChanges=int(g[0]!=g[key]),strict=int((H[0]*H[key]<0).any()),signs=int((H[0]!=H[key]).sum()),witnesses=witnesses,fixed=135*k,adaptive=8*(k+8)+7))
   if not case:
    # Out of model. Make eight false dissent bits appear on one original and
    # force eight more? Only one unique new spare link is needed. Probe it directly.
    t=next(j for j in range(k,9*k) if h[np.flatnonzero(C[j])[0]]!=h[0])
    survivors=np.flatnonzero(C[t])
    assert len(survivors)==1
    proof.append(dict(roster=i,wrongSpare=int(t),rival=int(survivors[0]),errors=8,false=1))
  np.savez_compressed(out/('logs%02d.npz'%i),**archive)
  print(i,len(rows),round(time.time()-start,2),flush=True)
 with (out/'Decisions.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow('roster kind tag stress copy paid policy live joint wrong pooled poolWrong panelSigns signWrong poolSigns psWrong'.split());w.writerows(rows)
 for name,z in [('Cases',audit),('Overflow',proof)]:
  (out/(name+'.json')).write_text(json.dumps(z,indent=2))
if __name__=='__main__':run()

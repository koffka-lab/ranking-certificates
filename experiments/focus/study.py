"""Matched trials. Key, intake, answers and measurement are separated from query selection."""
from pathlib import Path
import sys,os,time,numpy as np,json,csv,hashlib
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'blind'),str(D.parent/'pair')]
import seek,policy,rule,test
reps=8
modes=['early','scattered','wrongSpare','dispersed']
names=['split','splitChase','locate','burst']
def patterns(C,k,key,idx,case):
 rng=np.random.default_rng(967001+4*idx+case)
 order=np.stack([rng.permutation(64)for _ in C])
 panel=rng.permutation(64)
 flip=np.zeros((len(modes),len(C),64),bool)
 safe=np.flatnonzero(~C[:k,key])
 error=[safe[0],rng.choice(safe)]
 flip[0,error[0],order[error[0],:7]]=True
 flip[1,error[1],rng.choice(64,7,replace=False)]=True
 fake=rng.choice(np.flatnonzero(~C[k:9*k,key]))+k
 flip[2,fake,order[fake,:7]]=True
 flip[3,np.resize(rng.permutation(k),7),rng.choice(64,7,replace=False)]=True
 return order,panel,flip,error
def measure(j,out=D):
 info=json.loads((D/'Scored.json').read_bytes())['boards'][j]
 k=info['k'];n=k+4;B=24*k+9;Q=len(modes)*65
 with np.load(D/f'u{j:02d}.npz')as f:R,V=f['r'],f['v']
 for field,a in [('r',R),('v',V)]:assert hashlib.sha256(a.tobytes()).hexdigest()==info[field]
 allrows=[];logbook=[];traces={}
 for rep in range(reps):
  idx=j*reps+rep
  for case,(tag,L,m,tr,same) in enumerate(test.simulate(R,V,k,30000+idx)):
   m=m[np.argsort(m[:,0])];A=rule.candidates(m,n)
   pairs,C=policy.render_edges(m,A,n)
   H,G=rule.orders(A,rule.tables(R,L));h,g=rule.groups(A,H,G)
   truth=test.canonical(V[[0,8],:k].T);key=[test.canonical(x)for x in A].index(truth)
   assert (key==0)==(case==0)and len(same)==B
   order,panel,flip,err=patterns(C,k,key,idx,case)
   assert np.all(flip.sum((1,2))==7)
   cut=np.arange(Q)%65;pattern=np.arange(Q)//65
   def read(col,jj):
    z=order[col,jj]
    return ((panel[z]>=cut)&C[col,key])^flip[pattern,col,z],z
   prefix=f'{rep}_{case}_'
   for fld,v in [('base',m),('pairs',pairs),('order',order),('panel',panel),('flip',flip),('paid',tr)]:
    traces[prefix+fld]=np.asarray(v,dtype='u1')
   paid=B+len(tr);gold=np.r_[H[key].ravel(),G[key]]
   lost=np.flatnonzero(C[:k,key])
   witnesses=[]
   for x in err:
    w=[]
    for y in lost:
     z=np.flatnonzero(C[x]&C[y]);assert len(z)==1
     w.append(int(h[z[0]]!=h[key]))
    witnesses.append(w)
   logbook.append(dict(roster=j,rep=rep,kind=info['kind'],k=k,tag=tag,paid=paid,worlds=len(A),key=key,witness=witnesses,changed=int(h[0]!=h[key]),poolChanged=int(g[0]!=g[key]),strict=int((H[0]*H[key]<0).any())))
   for name in names:
    if name in ('split','locate'):log,ok,_=policy.schedule(k,Q,C,read,name)
    else:log,ok=seek.choose(k,Q,C,read,name)
    assert ok[:,key].all()and ok[64::65].all()
    assert log.max()<=255 and log.min()>=0
    traces[prefix+name]=log.astype('u1')
    actual=policy.outputs(ok,H,G);assert ((actual==2)|(actual==gold)).all()
    cnt=ok.sum(1);covered=actual!=2
    false=((actual[:,:1280]!=gold[:1280])&covered[:,:1280]).any(1)
    full=covered[:,:1280].all(1);pool=covered[:,1280:].all(1)
    nfull=covered[:,:1280].sum(1);npool=covered[:,1280:].sum(1)
    # Measured distance to a different output, queried transcript only.
    col,z,d=log.astype('i4').transpose(2,0,1)
    cert=np.zeros(Q,int)
    if case:
     extra=(d.astype(bool)&(col>=k)&C[col,key]).sum(1)
     if case==3:extra+=np.minimum(*[(d*(col==x)).sum(1)for x in lost])
     cert=extra
     assert (full[:130]|(cert[:130]<8)).all()
     for b,w in enumerate(witnesses):
      if all(w):assert np.array_equal(full[b*65:b*65+65],cert[b*65:b*65+65]>=8)
    for q in range(Q):
     allrows.append([j,info['kind'],rep,tag,modes[q//65],q%65,paid,name,cnt[q],int(full[q]),int(pool[q]),nfull[q],npool[q],int(false[q] and full[q]),cert[q]])
 with (out/f'rows{j:02d}.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow('roster kind rep tag regime copy paid policy live joint pooled signs pooledSigns false evidence'.split());w.writerows(allrows)
 (out/f'case{j:02d}.json').write_text(json.dumps(logbook,indent=1))
 np.savez_compressed(out/f'log{j:02d}.npz',**traces)
 print('Board',j,k,len(allrows),'complete',flush=True)
if __name__=='__main__':
 for j in range(len(json.loads((D/'Scored.json').read_bytes())['boards'])):
  if len(sys.argv)==1 or j%int(sys.argv[2])==int(sys.argv[1]):measure(j)

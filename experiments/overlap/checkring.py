"""Independent direct verification of the post hoc experiment using spare permutations."""
from pathlib import Path
import hashlib,time,itertools,json,sys,csv
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import ring,trials
from check import direct
perm=np.array(list(itertools.permutations(range(4))))
def make(A):
 # mark non-returner slots by difference from a complete index
 n=A.shape[2]+4
 rem=np.zeros((len(A),16,n),bool)
 np.put_along_axis(rem,A,True,axis=2)
 return np.where(~rem)[2].reshape(len(A),16,4)
def one(V,S,E):
 out=[]
 for l,r in E:
  Z=S[:,[l,r]].reshape(len(S),8)
  _,j,ind=np.unique(np.ascontiguousarray(Z).view('V64').ravel(),return_index=True,return_inverse=True)
  out.append((l,r,Z[j,:4],Z[j,4:],ind))
 return out
def tally(V,H,T):
 d=np.zeros(len(V),np.int16)
 for (l,r,x,y,m),(s,t)in zip(H,T):
  d+=np.sum(s[V[:,l]]!=t[V[:,r]],axis=1).astype('i2')
  d+=np.min(np.count_nonzero(s[x][:,None,:]!=t[y][:,perm],axis=2),axis=1)[m].astype('i2')
 return d
def run(p=D):
 start=time.time();n=tests=0;rows=iter(csv.DictReader((p/'Followup.csv').open()))
 for j in range(67):
  with np.load(p/('e%02d.npz'%j))as f:data=dict(f)
  with np.load(p/('p%02d.npz'%j))as f:R=f['r']
  for i,kind,rep,label,U,C,total,trace,N,V,F,key,v,a in trials.boardcase(j,p):
   A,_,_,_,_,H,P=direct(U,R);S=make(A)
   for mode in ['extra','ring','double']:
    E,T=data[mode+'E'],data[mode]
    for (l,r),(x,y)in zip(E,T):assert np.array_equal(x[V[l]],y[V[r]])
    plan=one(A,S,E)
    for law,B in ring.cases(E,T,U,V,v,a,label):
     row=next(rows)
     assert [int(row['roster']),int(row['rep']),row['attack'],row['mode'],row['law'],int(row['paid'])]==[i,rep,label,mode,law,total]
     d=tally(A,plan,B);assert row['digest']==hashlib.sha256(d.tobytes()).hexdigest()
     L=np.where(d<=1)[0];assert len(L)==int(row['live'])and len(L)>0
     panel=H[L];pool=P[L];di=(panel.max(0)==panel.min(0)).all(-1)
     assert int(row['nearest'])==np.min(np.delete(d,key))
     assert di.all()==int(row['full']) and int(row['wrong'])==int(di.all() and (panel[0]!=H[key]).any())
     assert (pool.max(0)==pool.min(0)).all()==int(row['pooled'])
     tests+=len(d);n+=1
  if j%15==0:print('checkring',j,round(time.time()-start,2),flush=True)
 assert next(rows,None)==None
 s=dict(rows=n,costs=tests);print(s);return s
if __name__=='__main__':
 z=run()
 if '--record'in sys.argv:(D/'RingChecked.json').write_text(json.dumps(z,indent=2))
 else:assert z==json.loads((D/'RingChecked.json').read_bytes())

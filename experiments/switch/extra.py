"""Post hoc stress test. All swaps at original settings, plus new common panel orders."""
from pathlib import Path
import sys,os,json,hashlib,concurrent.futures,itertools,csv,numpy as np
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'focus'),str(D.parent/'pair'),str(D.parent/'blind')]
import refine,seek,rule,policy
from verify_pair import alternative,direct
def part(worker):
 result=[]
 for j,k in enumerate((12,11)):
  with np.load(D/f'board{j}.npz')as f:V,R=f['v'],f['r']
  for num in range(1+8*k+worker,1+8*k+k*(k-1)//2,3):
   with np.load(D/f't{j}_{num:03d}.npz')as f:
    assert int(f['typ'])==3
    key=int(f['key']);m=f['m'].astype(int)
    A=rule.candidates(m,k+4);pairs,C=policy.render_edges(m,A,k+4)
    seq=alternative(m.tolist(),k+4)
    H,G=direct(R,V,np.array(seq))
    h={a:p.tobytes()for a,p in zip(seq,H)}
    labels=np.array([h[tuple(sorted(map(tuple,z)))]for z in A],dtype='V1280')
    assert tuple(sorted(map(tuple,A[key])))==tuple(sorted(zip(*V[[0,8],:k])))
    for repeat in range(2):
     if repeat==0:
      panel,order,flip=[f[z]for z in ['panel','order','flip']]
      base=f['splitChase']
     else:
      rng=np.random.default_rng(931217+1000*j+num)
      panel=rng.permutation(64);order=np.stack([rng.permutation(64)for _ in pairs])
      flip=np.zeros((3,len(pairs),64),bool);retained=np.flatnonzero(~C[:k,key])
      for w,u in enumerate([retained[0],rng.choice(retained[1:]),rng.choice(retained)]):
       flip[w,u,order[u,:7]if w<2 else rng.choice(64,7,replace=False)]=True
     q=195;idx=np.arange(q)
     def read(c,t):
      z=order[c,t];return ((panel[z]>=idx%65)&C[c,key])^flip[idx//65,c,z],z
     if repeat:base=seek.choose(k,q,C,read,'splitChase')[0]
     more,live=refine.choose(k,q,C,read)
     ok=[]
     for log in [base,more]:
      c,z,d=log.astype(int).transpose(2,0,1)
      assert log.shape==(195,24*k+9,3) and (np.diff(np.sort(c*64+z,axis=1),axis=1)>0).all()
      assert np.array_equal(((panel[z]>=idx[:,None]%65)&C[c,key])^flip[idx[:,None]//65,c,z],d)
      counts=np.bincount((idx[:,None]*len(pairs)+c).ravel(),weights=d.ravel(),minlength=q*len(pairs)).reshape(q,-1)
      good=counts@(~C).astype(float)<=7
      assert good[:,key].all()
      ok.append(~good[:,labels!=labels[key]].any(1))
     assert np.array_equal(good,live)
     if not repeat:assert np.array_equal(ok[0],f['splitChaseStats'][:,1]==1280)
     neq=(base!=more).any(2)
     stop=np.where(neq.any(1),neq.argmax(1),base.shape[1])
     x=np.zeros((195,k),bool)
     r,t=np.where((base[:,:,0]<k)&(base[:,:,2]!=0)&(np.arange(base.shape[1])<stop[:,None]))
     x[r,base[r,t,0]]=True
     assert (x.sum(1)[neq.any(1)]>=3).all()
     for w in range(3):
      sl=slice(w*65,w*65+65);a=ok[0][sl];b=ok[1][sl]
      result.append([j,repeat,w,num,int(a.sum()),int(b.sum()),int((b&~a).sum()),int((a&~b).sum()),int(a[32]),int(b[32]),hashlib.sha256(more[sl].tobytes()).hexdigest()])
   if worker==0 and (num-1-8*k)%24==0:print('extra',j,num,flush=True)
 return result
if __name__=='__main__':
 with concurrent.futures.ProcessPoolExecutor(max_workers=3)as pool:
  data=sorted(sum(pool.map(part,range(3)),[]))
 assert len(data)==121*6
 import io
 stream=io.StringIO();w=csv.writer(stream);w.writerow('roster newPanelOrder placement op split revised win loss midpointSplit midpointRevised logSHA256'.split());w.writerows(data)
 p=D/'Exploratory.csv'
 if '--record'in sys.argv:p.write_bytes(stream.getvalue().encode())
 else:assert p.read_bytes()==stream.getvalue().encode()
 for key,g in itertools.groupby(data,key=lambda x:x[:3]):
  print(key,np.array([z[4:10]for z in g]).sum(0).tolist())
 print('PASS extra study')

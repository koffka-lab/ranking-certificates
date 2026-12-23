"""Independent verification from full query ranks, paid bits and stored audit statistics."""
from pathlib import Path
import csv,sys,hashlib,json,itertools,time,collections
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import rule
def alternative(m,n):
 base=set(map(tuple,m));ans=[tuple(sorted(base))]
 for side in (0,1):
  spare=sorted(set(range(n))-{t[side]for t in base})
  for row in m:
   x,y=row
   for e in spare:
    ans.append(tuple(sorted((base-{(x,y)})|{(e,y)if side==0 else(x,e)})))
 for (x,y),(a,b)in itertools.combinations(m,2):
  ans.append(tuple(sorted((base-{(x,y),(a,b)})|{(a,y),(x,b)})))
 return ans
def direct(R,V,A):
 l=V[:8,V[0].argsort()];r=V[8:,V[8].argsort()]
 T=[]
 for i in range(8):
  u=l[i][A[:,:,0]]
  for j in range(8):
   v=r[j][A[:,:,1]]
   f=(R[0,i*8+j]==1).transpose(1,2,0)
   b=(R[1,i*8+j]==1).transpose(1,2,0)
   T.extend([f[u,v].sum(1,dtype='i2'),b[v,u].sum(1,dtype='i2')])
 H=np.stack(T,1);a,b=np.triu_indices(5,1)
 def sign(H):return np.ascontiguousarray(np.sign(H[...,a]-H[...,b]),dtype='i1')
 return sign(H),sign(H.sum(1))
def verify(p=D):
 start=time.time();log=json.loads((p/'Ledger.json').read_bytes())
 trials=iter(csv.DictReader((p/'Trials.csv').open()))
 outcomes=iter(csv.DictReader((p/'Outcomes.csv').open()))
 tot=rows=paid=close=protected=0;results=[]
 with np.load(p/'Paid.npz')as data:
  for num,(i,tag,C,same,ml,pre,digest,table)in enumerate(log):
   source=next(trials)
   if num%4==0:
    with np.load(p/('r%03d.npz'%i))as f:R,V=f['r'],f['v']
   n=V.shape[1];k=len(ml)
   byside=np.split(V,2)
   maps=[w.argsort(1)for w in byside]
   hist=data[str(num)]
   assert hashlib.sha256(hist.tobytes()).hexdigest()==digest and len(hist)==C*4+same*5
   cross=hist[:C*4].reshape(C,4);inner=hist[C*4:].reshape(same,5)
   assert len(np.unique(cross[:,:3],axis=0))==C and np.unique(inner[:,:4],axis=0).shape[0]==24*k+9==same
   sides=V.argsort(1)
   u,x,w,y,yes=inner.T
   assert np.array_equal((sides[u,x]==sides[w,y])&(u//8==w//8),yes.astype(bool))
   ids=V[[0,8]]
   B=np.zeros((n,n),bool);B[tuple(np.array(ml).T)]=1
   e,a,b,val=cross.T
   expected=B[V[0,sides[e//8,a]],V[8,sides[8+e%8,b]]]
   assert np.count_nonzero(expected!=val)<=7
   mask=np.random.default_rng(943000+i).integers(0,32768,(32,n,n),dtype=np.uint16)
   sets=alternative(ml,n);A=np.array(sets)
   clean=tuple(sorted(zip(*ids[:,:k])))
   t=sets.index(clean);assert t==int(source['reference'])
   x,y=A[:,:,0],A[:,:,1];un=np.zeros((len(A),n,n),bool)
   un[np.arange(len(A))[:,None],x,y]=True
   H,P=direct(R,V,A)
   # Compute sums as products of the matching incidence matrix, without invoking the encoder.
   z=np.arange(1,n+1,dtype=np.int64)
   m=np.array([((z**j)@un@z)%31 for j in (1,2,3)])
   code=(np.array([1,32,1024])@m).astype('i8')
   assert len(np.unique(code))==len(sets)and code[t]==pre
   assert hashlib.sha256(code.tobytes()+H.tobytes()+P.tobytes()).hexdigest()==table
   assert all(rule.solve(ml,n,v)==s for s,v in zip(sets,code))
   assert np.count_nonzero((code-code[0])%32==0)==1
   for b in [5,10,15]:
    words,length,positions=rule.words(b);token=pre%(1<<b)
    allbits=words[token]^np.array([0]+[1<<j for j in range(length)])
    assert np.all(rule.recover(allbits,positions,length)==token)
    protected+=len(allbits)
   col=un.any(1);row=un.any(2)
   marginal=((row+col.astype(int))@z)%31
   membership=np.stack([row,col],2).reshape(len(A),-1)[:,:15]@(2**np.arange(15))
   random=np.zeros((32,len(A)),dtype=np.uint16)
   for u in range(k):random^=mask[:,x[:,u],y[:,u]]
   def classify(h):
    lab={};return np.array([lab.setdefault(r.tobytes(),len(lab))for r in h])
   g,h=classify(H),classify(P)
   pairs=n-k
   q=[len(set(g[np.r_[0,u:u+pairs]]))for u in range(1,2*k*pairs+1,pairs)]
   assert max(q)==int(source['maxClique'])
   if tag=='unchanged'and n==30:assert max(q)==23;close+=1
   assert int(source['paid'])==C+same
   for j in range(109):
    entry=next(outcomes);r=entry['policy'];bits=int(entry['bits']);numMask=int(entry['mask'])
    assert (entry['tag'],int(entry['roster']),int(entry['paid']))==(tag,i,C+same)
    if r=='agreement':keep=[0]
    elif r=='envelope':keep=np.arange(len(A))
    else:
     vals={'marginal':marginal,'membership':membership,'parity':random[numMask]}.get(r,code)
     keep=np.flatnonzero((vals-vals[0 if r=='intakeWrong'else t])%(2**bits)==0)
     if r=='reject':keep=keep[keep==0]
    assert len(keep)==int(entry['live'])
    for labels,key,wrong in [(g,'panel','wrong'),(h,'pool','poolwrong')]:
     unique=set(labels[keep]);known=len(unique)==1
     assert known==int(entry[key])and (known and labels[t] not in unique)==int(entry[wrong])
    rows+=1
   tot+=len(A);paid+=C+same
   if num%100==0:print('verified',num,round(time.time()-start,1),flush=True)
 assert next(outcomes,None)==next(trials,None)==None
 report=dict(runs=len(log),paid=paid,allFeasible=tot,corrected=tot,policyRows=rows,cliques23=close,storagePaths=protected)
 print(report);return report
if __name__=='__main__':
 z=verify()
 if '--record'in sys.argv:(D/'Checked.json').write_text(json.dumps(z,indent=2))
 else:assert z==json.loads((D/'Checked.json').read_bytes())

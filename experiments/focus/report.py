import csv,json,numpy as np,collections
from pathlib import Path
D=Path(__file__).resolve().parent
def report(p=D):
 n=11
 cases=[];kinds=['early','scattered','wrongSpare','dispersed'];algs=['split','splitChase','locate','burst']
 y=np.zeros((n,8,4,4,4,65,6),'i4')
 for i in range(n):
  cases.extend(json.loads((p/f'case{i:02d}.json').read_bytes()))
  with (p/f'rows{i:02d}.csv').open()as f:
   a=csv.reader(f);next(a)
   m=np.array([[int(x[t])for t in [9,10,11,12,13,6]] for x in a],'i4')
   y[i]=m.reshape((8,4,4,4,65,6))
 assert (y[...,5]==y[:,:,:,0:1,0:1,0:1,5]).all()and(y[...,4]==0).all()
 records=[];intervals=[];rng=np.random.default_rng(969202)
 draws=np.column_stack([rng.integers(0,7,(10000,7)),rng.integers(7,11,(10000,4))])
 for t,name in enumerate(kinds):
  z=y[:,:,1:,:,t,:,0]
  for j in range(3):
   for c in ('all','32'):
    d=(z[:,:,:,3,:]-z[:,:,:,j,:])
    if c=='32':d=d[:,:,:,32:33]
    block=d.mean((1,2,3))
    v=100*block[draws].mean(1)
    intervals.append(dict(regime=name,vs=algs[j],copy=c,win=int((d>0).sum()),tie=int((d==0).sum()),loss=int((d<0).sum()),rosterW=int((block>0).sum()),rosterL=int((block<0).sum()),pp=100*d.mean(),CI=np.quantile(v,[.025,.975]).tolist(),details=(100*block).round(4).tolist()))
  for key,sl in [('all',slice(None)),('ECG',slice(0,7)),('Gaze',slice(7,11)),('Gaze56',slice(7,9)),('Gaze78',slice(9,11))]:
   for tag,index in [('altered',slice(1,4)),('controls',slice(1)),('left',slice(1,2)),('right',slice(2,3)),('swap',slice(3,4))]:
    a=y[sl,:,index,:,t,:,:]
    for j,alg in enumerate(algs):
     allof=a[:,:,:,j,:,:].reshape(-1,65,6);x=allof.sum(0)
     for c,b in enumerate(x):
      records.append([key,tag,name,alg,c,len(allof),*b.tolist()])
     records.append([key,tag,name,alg,'all',65*len(allof),*x.sum(0).tolist()])
  print(name,'all',z.sum((0,1,2,4)),'32',z[:,:,:,:,32].sum((0,1,2)),'ECG',z[:7].sum((0,1,2,4)),'Gaze',z[7:].sum((0,1,2,4)))
 out=dict(cases=len(cases),budget=sum(a['paid']for a in cases),extra=sum(24*a['k']+9 for a in cases),changed=sum(a['changed']for a in cases),poolChanged=sum(a['poolChanged']for a in cases),strict=sum(a['strict']for a in cases))
 print(out)
 (p/'Paired.json').write_text(json.dumps(dict(facts=out,comparison=intervals),indent=2))
 with (p/'Summary.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow('source tag regime method copy trials full pooled signs poolSigns false paid'.split());w.writerows(records)
if __name__=='__main__':report()

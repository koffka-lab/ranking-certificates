"""Check the origin of identical paired totals after the two label sensitivity changes."""
from pathlib import Path
import numpy as np,json,sys
D=Path(__file__).resolve().parent
def run():
 res=[]
 for j,restrict in [(0,False),(2,False),(0,True),(2,True)]:
  n=logdiff=maskdiff=same=decisions=full=multiple=partial=events=0
  for p in sorted(D.glob(f't{j}_*.npz')):
   with np.load(p)as a,np.load(D/(f't{j+1}'+p.name[2:]))as b:
    if restrict and a["typ"]!=3:continue
    n+=1
    for name in ('splitChase','safe'):
     x=a[name+'Stats'];y=b[name+'Stats']
     decisions+=len(x)
     logdiff+=int(np.any(a[name]!=b[name],axis=(1,2)).sum())
     maskdiff+=int((x[:,0]!=y[:,0]).sum())
     same+=int(((x[:,1]==1280)==(y[:,1]==1280)).sum())
     for z in [x,y]:
      full+=int((z[:,1]==1280).sum())
      multiple+=int(((z[:,1]==1280)&(z[:,0]>1)).sum())
     partial+=int((x[:,1]!=y[:,1]).sum())
     events+=int((x[:,2]!=y[:,2]).sum())
  res.append(dict(group=j,swapOnly=restrict,differentLogs=logdiff,differentLiveCounts=maskdiff,cases=n,compared=decisions,sameFullDecision=same,fullBothSummed=full,nonuniqueFull=multiple,differentCountsOfDecidedSigns=partial,differentCountsOfPooledSigns=events))
 print(res)
 return res
if __name__=='__main__':
 z=run();p=D/'Diagnostic.json'
 if '--record'in sys.argv:p.write_text(json.dumps(z,indent=2))
 else:assert json.loads(p.read_bytes())==z

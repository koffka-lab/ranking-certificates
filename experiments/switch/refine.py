"""Exploratory only. Resolve possible seven-reading prefixes before focusing. Only the paid reply interface, apparent edge incidence and k enter."""
import numpy as np
def choose(k,q,C,read,mode='safe'):
 rows=np.arange(q);B=24*k+9;p=len(C)
 num=np.zeros((q,p),'i2');diss=np.zeros_like(num);log=np.empty((q,B,3),'u1')
 loss=np.zeros((q,C.shape[1]),'i2')
 assert (C[k:].sum(1)==1).all() and p<=256
 who=C[k:].argmax(1);mask=C[:k].T[who];sw=mask.sum(1)==2
 a=mask.argmax(1);b=k-1-mask[:,::-1].argmax(1)
 compatible=np.ones((q,k),bool)
 for t in range(B):
  n=num[:,:k];d=diss[:,:k];seen=d>0;count=seen.sum(1)
  live=loss<=7;free=num[:,k:]<64
  consistent=compatible&seen
  # A dissenting original whose paid prefix could be one persistent cluster.
  flagged=consistent&(consistent.sum(1)==1)[:,None]&(count>=2)[:,None]
  clean=seen&~flagged if mode!='plain' else seen
  # Ambiguous initial denials are resolved by reading the same original until
  # a match to intake, or one reading after the possible cluster.
  probe=consistent&(n<7)&(count>=3)[:,None]
  orig=np.where(n>=64,30000,np.where(seen&(count>=2)[:,None],24000,n)).astype('i2')
  valid=(count>=2)|(d.max(1)>7)
  ready=clean[:,a]&clean[:,b]&live[:,who]&free&valid[:,None]
  triple=(count>=3)[:,None]
  ready&=~triple|sw
  # If prefix evidence is absent or contradictory, retain all plausible pairs.
  spare=np.where(ready,num[:,k:],30000)
  j=spare.argmin(1)
  mult=2 if mode=='survey' else 1
  col=np.where((spare[rows,j]<30000)&((mult*spare[rows,j]<orig.min(1))|(count>=3)),j+k,orig.argmin(1))
  if mode not in ('plain','soft'):
   col=np.where(probe.any(1),np.where(probe,n,30000).argmin(1),col)
  if mode in ('pivot','safe'):
   # Until swap evidence, exactly preserve strengthened splitting.
   val=live.astype('f4')@C.T.astype('f4')
   split=np.where(num<64,128*np.minimum(val,live.sum(1)[:,None]-val)-num,-100000).argmax(1)
   cert=(count>=3)
   if mode=='pivot':cert|=((seen&~compatible).sum(1)>=2)
   col=np.where(cert,col,split)
  # A positive new edge supports only one operation. Stay on that operation,
  # with the two edges of a swap at equal priority.
  pos=diss[:,k:];best=np.where(live[:,who],pos,-1).argmax(1)
  take=(pos[rows,best]>0)&live[rows,who[best]]
  chase=np.where((who[None,:]==who[best,None])&free,num[:,k:],30000)
  z=chase.argmin(1)
  col=np.where(take&(chase[rows,z]<64),k+z,col)
  # Exhaustion of both new links makes the weaker dropped original decisive.
  x,y=a[best],b[best]
  pick=np.where((n[rows,x]<64)&((d[rows,x]<=d[rows,y])|(n[rows,y]==64)),x,y)
  if mode in ('pivot','safe'):
   col=np.where(take&(chase[rows,z]==30000)&~cert,split,col)
  col=np.where(take&sw[best]&(chase[rows,z]==30000)&(cert if mode in ('pivot','safe')else True),pick,col)
  col=np.where(num[rows,col]<64,col,num.argmin(1))
  j=num[rows,col];assert (j<64).all()
  v,panel=read(col,j)
  check=col<k
  compatible[rows[check],col[check]]&=(v[check]==(j[check]<7))
  log[:,t,0]=col;log[:,t,1]=panel;log[:,t,2]=v
  num[rows,col]+=1;diss[rows,col]+=v;loss+=v[:,None]*~C[col]
 return log,loss<=7



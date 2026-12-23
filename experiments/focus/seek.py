"""Policy. No score, participant identifiers, secret error masks or truth input."""
import numpy as np
def choose(k,q,C,read,mode='pursue'):
 rows=np.arange(q);B=24*k+9;p=len(C);num=np.zeros((q,p),'i2');diss=np.zeros_like(num)
 loss=np.zeros((q,C.shape[1]),'i2');log=np.empty((q,B,3),'u1')
 # Each new edge supports one possible change.
 assert C[k:].sum(1).min()==C[k:].sum(1).max()==1
 who=C[k:].argmax(1);mask=C[:k].T[who];size=mask.sum(1)
 a=mask.argmax(1);b=k-1-mask[:,::-1].argmax(1)
 for t in range(B):
  seen=diss[:,:k]>0
  live=loss<=7
  if mode=='splitChase':
   z=live.astype('f4')@C.T.astype('f4')
   col=np.where(num<64,128*np.minimum(z,live.sum(1)[:,None]-z)-num,-100000).argmax(1)
  else:
   tried=num[:,:k]
   # The original links remain discovery opportunities.
   base=np.where(tried<64,tried,30000)
   orig=base.argmin(1)
   ready=seen[:,a]&seen[:,b]&live[:,who]
   if mode in ('burst','cross','parallel'):
    count=seen.sum(1)
    # An extra dissenting original beyond the single possible burst suggests a true loss.
    ready &= ((count>=2)|(diss[:,:k].max(1)>7))[:,None]
    # Three divergent originals suggest a swap. Probe its cross-links.
    if mode!='parallel':
     triple=(count==3)[:,None] & (ready&(size==2)&(num[:,k:]<64)).any(1)[:,None]
     ready &= (~triple)|(size==2)
     base=np.where(triple,29500,base)
   private=np.where(ready&(num[:,k:]<64),num[:,k:],30000)
   j=private.argmin(1)
   if mode=='burst':
    base=np.where((base<64)&seen&(seen.sum(1)>=2)[:,None],29000,base)
    orig=base.argmin(1)
   col=np.where(private[rows,j]<base[rows,orig],j+k,orig)
  if mode!='scan':
   # Pursue any new edge with a dissent, using both directions for swaps.
   has=diss[:,k:]>0
   best=np.where(has&live[:,who],diss[:,k:],-1).argmax(1)
   position=who[best]
   chase=np.where((who[None,:]==position[:,None])&(num[:,k:]<64),num[:,k:],30000)
   j=chase.argmin(1)
   col=np.where(has[rows,best]&live[rows,position]&(chase[rows,j]<64),k+j,col)
  # In a saturated or inconsistent history use a distinct fallback question.
  col=np.where(num[rows,col]<64,col,num.argmin(1))
  j=num[rows,col];assert (j<64).all()
  d,z=read(col,j)
  log[:,t,0]=col;log[:,t,1]=z;log[:,t,2]=d
  num[rows,col]+=1;diss[rows,col]+=d;loss+=d[:,None]*~C[col]
 return log,loss<=7

"""Compress balanced splitting with follow-up. The callback takes only purchased entries."""
import numpy as np
def choose(k,q,C,read,mode='cluster'):
 B=24*k+9;rows=np.arange(q);p=len(C)
 m=C[:k].T;who=C[k:].argmax(1);mask=m[who];swap=mask.sum(1)==2
 a=mask.argmax(1);b=k-1-mask[:,::-1].argmax(1)
 assert (C[k:].sum(1)==1).all()and p<256
 virt=np.zeros((q,p),'i2');num=np.zeros_like(virt);diss=np.zeros_like(virt)
 loss=np.zeros((q,C.shape[1]),'i2');paid=np.zeros(q,'i2');log=np.empty((q,B,3),'u1')
 possible=np.ones((q,k),bool);M=C.T.astype('f4')
 def ask(i,c):
  j=num[i,c];assert (j<64).all()
  d,z=read(i,c,j)
  log[i,paid[i],0]=c;log[i,paid[i],1]=z;log[i,paid[i],2]=d
  u=c<k
  possible[i[u],c[u]]&=(d[u]==(j[u]<7))
  paid[i]+=1;num[i,c]+=1;diss[i,c]+=d;loss[i]+=d[:,None]*~C[c]
 for t in range(B):
  live=loss<=7
  z=live.astype('f4')@M
  col=np.where(virt<64,128*np.minimum(z,live.sum(1)[:,None]-z)-virt,-100000).argmax(1)
  has=diss[:,k:]>0
  best=np.where(has&live[:,who],diss[:,k:],-1).argmax(1)
  leader=who[best]
  chase=np.where((who[None,:]==leader[:,None])&(virt[:,k:]<64),virt[:,k:],30000)
  j=chase.argmin(1)
  hasnew=has[rows,best]&live[rows,leader]
  col=np.where(hasnew&(chase[rows,j]<64),k+j,col)
  # Skip only when the edge cannot supply a dissent under the placement law.
  d=diss[:,:k];seen=d>0;count=seen.sum(1)
  x=who[np.maximum(col-k,0)]
  uncovered=seen&~m[x]
  bad=(uncovered.sum(1)>1)|(uncovered&(d>7)).any(1)|(hasnew&(x!=leader))
  if mode=='early':bad|=(uncovered&~possible).any(1)
  skip=np.where(col<k,(count>=3)&~seen[rows,np.minimum(col,k-1)],bad)
  # Monotonicity of the impossible-edge condition, no skipped prefix before a paid entry.
  i=rows[~skip];assert np.array_equal(virt[i,col[i]],num[i,col[i]])
  ask(i,col[i]);virt[rows,col]+=1
 saved=B-paid.copy()
 # Use the remaining budget to collect real, operation-specific evidence.
 for _ in range(saved.max()):
  i=rows[paid<B];d=diss[i,:k];n=num[i,:k];seen=d>0;count=seen.sum(1)
  live=loss[i]<=7
  flagged=seen&possible[i]
  good=seen&~(flagged&(flagged.sum(1)==1)[:,None]&(count>=2)[:,None])
  active=good[:,a]&good[:,b]&live[:,who]&((count<3)[:,None]|swap)
  orig=np.where(n>=64,30000,np.where(seen,24000,n))
  new=num[i,k:]
  eligible=active&(new<64)
  score=np.where(eligible,new,30000)
  j=score.argmin(1);r=np.arange(len(i))
  col=np.where((score[r,j]<30000)&((score[r,j]<orig.min(1))|(count>=3)),k+j,orig.argmin(1))
  pos=diss[i,k:];best=np.where(live[:,who],pos,-1).argmax(1)
  take=(pos[r,best]>0)&live[r,who[best]]
  chase=np.where((who[None,:]==who[best,None])&(new<64),new,30000)
  z=chase.argmin(1)
  col=np.where(take&(chase[r,z]<64),k+z,col)
  x,y=a[best],b[best]
  pick=np.where((n[r,x]<64)&((d[r,x]<=d[r,y])|(n[r,y]==64)),x,y)
  col=np.where(take&swap[best]&(chase[r,z]==30000),pick,col)
  col=np.where(num[i,col]<64,col,num[i].argmin(1))
  ask(i,col)
 assert (paid==B).all()
 return log,loss<=7,saved

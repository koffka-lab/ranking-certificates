"""No truth or simulation labels here. Link IDs index the apparent pairs first."""
import numpy as np
def schedule(k,Q,changed,read,method):
 # rows in batch are independent runs. read accepts one proposed question per run.
 rows=np.arange(Q);B=24*k+9;p=len(changed);r=8
 num=np.zeros((Q,p),'i2');neg=np.zeros_like(num);loss=np.zeros((Q,changed.shape[1]),'i2')
 log=np.zeros((Q,B,3),'i2')
 masks=changed.astype('f4').T.copy()
 for t in range(B):
  if method in ('fixed','original'):
   col=np.full(Q,t%(k*9 if method=='fixed'else k),int)
  elif method=='split':
   active=(loss<r).astype('f4')
   z=active@masks
   gain=np.minimum(z,active.sum(1,keepdims=True)-z)
   col=np.where(num<64,128*gain-num,-1e5).argmax(1)
  else:
   assert method=='locate'
   # Complete initial checks on all apparent pairs. Neither reply is trusted by itself.
   a=num[:,:k];x=neg[:,:k]
   init=(x<r)&(a-x<r)
   need=init.any(1)
   suspect=x.argmax(1)
   seen=x[rows,suspect]>=r
   # Continue original links when no loss is located. Ties favor greater dissent.
   score=np.where(a<64,64*a-x,30000)
   col=np.where(need,np.where(init,a,30000).argmin(1),score.argmin(1))
   # On evidence for a loss, probe eight replacements and other possible losses.
   if (seen&~need).any():
    opts=k+8*suspect[:,None]+np.arange(8)
    z=num[rows[:,None],opts];w=neg[rows[:,None],opts]
    stay=(w<r)&(z-w<r)
    j=np.where(stay,z,30000).argmin(1)
    first=opts[rows,j]
    pool=np.column_stack([np.broadcast_to(np.arange(k),(Q,k)),opts])
    u=num[rows[:,None],pool];v=neg[rows[:,None],pool]
    # low samples per dissent first. No unknown mode or true label supplied.
    cost=np.where((u<64)&(pool!=suspect[:,None]),(u+1.)/(v+1.),1e6)
    follow=pool[rows,cost.argmin(1)]
    col=np.where(seen&~need,np.where(stay.any(1),first,follow),col)
  j=num[rows,col]
  assert (j<64).all(), (method,t,j.max())
  dissent,panel=read(col,j)
  log[:,t,0]=col;log[:,t,1]=panel;log[:,t,2]=dissent
  num[rows,col]+=1;neg[rows,col]+=dissent
  loss+=dissent[:,None]*(~changed[col])
 return log,loss<=7,((neg.T.sum(0)[:,None]+(num-2*neg).astype('f4')@changed.astype('f4'))<=7)
def outputs(ok,h,g):
 # Decide signs separately. A complete order requires every sign.
 h2=h.reshape(len(h),-1);a=np.concatenate((h2,g),1)
 at=ok.argmax(1);live=ok.sum(1);nonempty=live>0
 # Exact equality via the integer first and second moments in small ranges.
 S=ok.astype('f4');tot=S@a.astype('f4');sqr=S@(a*a).astype('f4')
 fixed=(sqr*live[:,None]==tot*tot)&nonempty[:,None]
 return np.where(fixed,a[at],2).astype('i1')
def render_edges(m,A,n):
 k=len(m)
 pairs=list(map(tuple,m))
 for x,y in m:
  pairs.extend([(u,y)for u in sorted(set(range(n))-set(m[:,0]))])
  pairs.extend([(x,v)for v in sorted(set(range(n))-set(m[:,1]))])
 pairs.extend((x,v)for x,y in m for u,v in m if x!=u)
 assert len(pairs)==len(set(pairs))
 dense=np.zeros((len(A),n,n),bool)
 dense[np.arange(len(A))[:,None],A[:,:,0],A[:,:,1]]=True
 delta=dense^dense[0]
 x,y=np.array(pairs).T
 change=delta[:,x,y].T
 assert change.sum()==delta.sum()
 return np.array(pairs),change


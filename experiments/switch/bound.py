"""Independent small-instance check of the replacement transcript criterion."""
import itertools,numpy as np
k=4
A=set((i,i)for i in range(k))
moves=[]
for u in A:
 for e in [(k,u[1]),(u[0],k)]:moves.append((A-{u})|{e})
edges=[(i,j) for i in range(k+1)for j in range(k+1)if i!=j]
d=np.array(list(itertools.product(range(9),repeat=k)))
m=len(d);total=valid=0
# At most one confirmed new edge is possible for a replacement. Include all pairs as negative controls.
for size in [0,1,2]:
 for yes in itertools.combinations(edges,size):
  direct=np.zeros(m,bool)
  for cand in moves:
   if set(yes)-cand:continue
   # Exempt each retained original in turn. All other retained links must have zero denials.
   for u in cand&A:
    direct|=(d[:,u[0]]<=7)&(d[:,[i for i,j in (cand&A)-{u}]].sum(1)==0)
  convenient=np.zeros(m,bool)
  for i in range(k):
   if not yes or (size==1 and yes[0]in [(i,k),(k,i)]):
    z=np.delete(d,i,axis=1)
    convenient|=((z>0).sum(1)<=1)&(z.sum(1)<=7)
  assert np.array_equal(direct,convenient)
  assert not direct[(d>0).sum(1)>=3].any()
  total+=m;valid+=int(direct.sum())
print('PASS total, compatible',total,valid)

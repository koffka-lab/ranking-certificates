"""Exhaustive controls, independent of measured rankings."""
import sys,os,math,json,itertools,collections,time
from pathlib import Path
import numpy as np
sys.path.insert(0,os.getcwd())
import minimum
def check_masks():
    # Generate boards explicitly. A returner is moved from slot 0 to 1 in one or two views.
    def ref(slots):
        return np.array([(2*slots[i]+slots[4+j])for i,j in itertools.product(range(4),repeat=2)])
    original=ref([0]*8)
    roles=[(a,)for a in range(8)]+list(itertools.product(range(4),range(4,8)))
    lost=np.stack([ref([int(i in which)for i in range(8)])!=original for which in roles])
    flags=(1<<np.arange(24,dtype='i8'))@lost.astype('i8')
    # No appeal to a graph-cover reduction. Try literal subsets of the 16 positives.
    best=np.full(1<<24,17,'u1')
    n=0
    for size in range(17):
        for subset in itertools.combinations(range(16),size):
            hit=0
            for idx in subset:hit|=int(flags[idx])
            best[hit]=min(size,int(best[hit]));n+=1
    assert n==65536
    for i in range(24):
        v=best.reshape(-1,2,1<<i);np.minimum(v[:,0],v[:,1],out=v[:,0])
    assert best.max()==4
    # Compute the formula independently for all marked views x edge families.
    pc=np.array([i.bit_count()for i in range(16)],'u1')
    left=np.tile(np.arange(16),16);right=np.repeat(np.arange(16),16).astype('u1')
    pairs=np.arange(65536,dtype='i4')
    formula=np.full((65536,256),9,'u1')
    for mask in range(16):
        y=np.zeros(len(pairs),'u1')
        for i in range(4):
            if not mask>>i&1:y|=((pairs>>(4*i))&15).astype('u1')
        cols=np.where((left&~mask)==0)[0]
        for r in range(16):
            idx=cols[right[cols]==r]
            candidate=np.maximum(pc[y|r],pc[mask])
            for j in idx:np.minimum(formula[:,j],candidate,out=formula[:,j])
    assert np.array_equal(formula.ravel(),best)
    return dict(configurations=best.size,subsets=n,histogram=np.bincount(best).tolist())
def controls():
    # Every distinct consistent board for three slots with one/two returners, name quotient fixed at first left.
    hist={};comparisons=0
    rng=np.random.default_rng(82632)
    R=rng.integers(0,3,size=(16,2,7,3));count=0
    for k in (1,2):
        buckets=collections.Counter()
        choices=np.array(list(itertools.permutations(range(3),k)))
        keep=np.flatnonzero(np.all(np.diff(choices,axis=1)>0,axis=1))
        truth=np.tile(np.arange(k),(8,1))
        # Compare every assignment to a canonical reference of each allowed size.
        targets=[np.tile(np.arange(t),(8,1)) for t in (1,2)]
        def pack(v):
            mat=3*v[...,np.arange(16)//4,:]+v[...,4+np.arange(16)%4,:]
            return np.sum(1<<mat,axis=-1).astype('i4')
        anchors=[pack(v)for v in targets]
        pop=np.array([i.bit_count()for i in range(512)],'u1')
        total=len(keep)*len(choices)**7
        for z in range(0,total,16384):
            ids=np.arange(z,min(total,z+16384))
            coord=np.array(np.unravel_index(ids,(len(keep),)+(len(choices),)*7)).T
            coord[:,0]=keep[coord[:,0]]
            board=pack(choices[coord])
            for t,A in enumerate(anchors,1):
                dist=pop[board^A].sum(1)
                buckets.update((t,int(x))for x in dist[dist<=16])
                if t!=k: assert dist.min()>=16
                if t==1 and k==2:
                    extends=((board&A)==A).all(1)
                    assert np.array_equal(extends,dist==16)
                comparisons+=len(dist)
        hist[k]={str(key):v for key,v in sorted(buckets.items())}
        assert buckets[k,0]==1 and buckets[k,8]==8*k*(3-k) and buckets[k,14]==16*k*(3-k)**2
        assert sum(v for (t,d),v in buckets.items()if 0<d<16 and d not in (8,14))==0
        count+=total
        if k==2:assert buckets[1,16]==2**8
    return dict(boards=count,comparisons=comparisons,nearby=hist)
if __name__=='__main__':
    data=dict(masks=check_masks(),boards=controls())
    Path('Finite.json').write_text(json.dumps(data,indent=2));print(data)

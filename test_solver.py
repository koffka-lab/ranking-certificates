"""Compare the fast path against an independent search including tied pivots."""
import itertools
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import policy, finite, certificates

def run():
    count = tied = 0
    for q in range(2,12):
        for pop in finite.populations(q):
            for groups in finite.groupings(pop):
                s,u,y,g=zip(*[(*v,c) for c,row in enumerate(groups) for v in row])
                cost,plan=policy.adaptive(s,u,y,g)
                expected=certificates.search(certificates.canonical(groups))[0]
                assert cost==expected
                pivots=[i for i,k in enumerate(y) if k==max(y)]
                assert plan[0]==pivots[0]
                assert all(policy.formula(s,u,g,p)[0]==cost for p in pivots)
                assert policy.adaptive(s[::-1],u[::-1],y[::-1],g[::-1])[0]==cost
                tied+=int(len(pivots)>1)
                count+=1
    assert count==25020
    for n in (16,32,64,128,1024,8192):
        assert policy.adaptive((1,)*n,(n-1,)*n,(1,)*n,tuple(range(n)))[0]==n-1
    print('PASS',count,'finite games,',tied,'tied pivot cases, large tied inputs through 8192 slots')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()

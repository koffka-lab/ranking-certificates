"""First dimension for an unavoidable gap in graphs with only double threats, uniform weights."""
import sys,os,collections,itertools,math,json
import numpy as np
from pathlib import Path
sys.path.insert(0,os.getcwd());import choose,events
def path_or_fail(q,e):
    graph=sum(1<<(2*q+z)for z in e)
    opt=choose.exact(q,graph)
    assert len(opt)==choose.complement(q,graph)[0]
    path=choose.plain(q,graph,False)
    if len(path)==len(opt):return True
    alt,n=choose.anytie(q,graph,None,len(opt))
    return alt is not None
def test5():
    # Sort the five rows. A permutation does not change the existence of a legal optimum greedy path.
    patterns=0;total=0;bad=[]
    q=5
    for rows in itertools.combinations_with_replacement(range(1<<q),q):
        raw=sum(r<<(i*q)for i,r in enumerate(rows))
        copies=math.factorial(q)//math.prod(math.factorial(t)for t in collections.Counter(rows).values())
        total+=copies;patterns+=1
        if not path_or_fail(q,list(choose.bits(raw))):bad.append((raw,copies))
        if patterns%40000==0:
            choose.exact.cache_clear();choose.plain.cache_clear();choose.complement.cache_clear()
    assert total==2**25
    return dict(patterns=patterns,total=total,bad_count=sum(c for v,c in bad),example=min(bad)if bad else None)
def witness(q,e):
    # Direct all paths expansion and reverse trim on an ordinary set of covered edge numbers.
    deck={h:{i for i in e if h//q==i//q or h%q==i%q}for h in range(q*q)}
    def all_paths(active,chosen):
        if not active:
            r=chosen.copy()
            for h in reversed(chosen):
                if set(e)<=set().union(*(deck[x] for x in r if x!=h)):r.remove(h)
            assert len(chosen)==len(r)==4
            assert all(set().union(*(deck[x]for x in chosen if x!=h))!=set(e)for h in chosen)
            yield len(r)
            return
        gains=[len(active&deck[h])for h in range(q*q)]
        best=max(gains)
        for h,u in enumerate(gains):
            if u==best:yield from all_paths(active-deck[h],chosen+[h])
    results=dict(collections.Counter(all_paths(set(e),[])))
    if q==6:
        assert [h for h in deck if len(deck[h])==max(map(len,deck.values()))]==[15]
        assert results=={4:66}
    exact=choose.exact(q,sum(1<<(2*q+j)for j in e))
    assert min(results)>len(exact) and not path_or_fail(q,e)
    assert all(set().union(*(deck[i]for i in combo))!=set(e)for combo in itertools.combinations(range(q*q),len(exact)-1))
    U=np.zeros((2*q,1),'i2');P=np.zeros((2*q*q,7,3),'i2')
    for edge in e:P[2*edge,0,1]=1;P[2*edge,1:,1]=2
    H,W=events.classify(U,P)
    assert np.array_equal(W[:,0],events.independently(U,P,0)[1])
    assert W[:,0,0].tolist()==[0]*(2*q)+[2*int(i in e)for i in range(q*q)]
    return dict(views=q,edges=e,paths=results,exact=exact)
if __name__=='__main__':
    r=test5()
    d={'five':r,'six':witness(6,[0,10,12,14,16,20,21,23,25,26,27,33,35])}
    if r['example']:d['witness_five']=witness(5,list(choose.bits(r['example'][0])))
    print(d);Path('Threshold.json').write_text(json.dumps(d,indent=2))

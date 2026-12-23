"""Secondary exact versus greedy comparison on identical conflict sets."""
import sys,os,json,csv,numpy as np
from pathlib import Path
from functools import lru_cache
sys.path.insert(0,os.getcwd())
tags=['C2','C36']
def changed(h,m):
    if m<4:return h//4==m
    if m<8:return h%4==m-4
    return h//4==(m-8)//4 or h%4==(m-8)%4
groups=[[i for i in range(24)if changed(h,i)]for h in range(16)]
@lru_cache(None)
def select(weights):
    active={i for i,v in enumerate(weights)if v}
    remain=set(active);chosen=[]
    while remain:
        h=max(range(16),key=lambda j:sum(weights[i] for i in groups[j]if i in remain))
        assert set(groups[h])&remain
        chosen.append(h);remain.difference_update(groups[h])
    for h in reversed(chosen.copy()):
        if all(any(i in groups[j]for j in chosen if j!=h)for i in active):chosen.remove(h)
    assert all(any(i in groups[j]for j in chosen)for i in active)
    return tuple(chosen)
def counterexample():
    # A realizable weak order with a strict gap versus both greedy heuristics.
    import moves,minimum
    edges=[0,1,6,8,9,15]
    U=np.zeros((8,1),'i4');S=np.tile([1,2],(8,1))
    P=np.zeros((16,2,7,3),'i4')
    for e in edges:
        P[e,0,0,1]=1;P[e,0,1:,1]=2
    H,A,B=moves.primary(U,P,S);assert moves.direct(U,P,S,H,A,B)==80
    counts=np.r_[np.count_nonzero(A&1,axis=(1,2)),np.count_nonzero(B&1,axis=(1,2))]
    assert sorted(np.flatnonzero(counts))==[e+8 for e in edges] and counts.sum()==12
    v=select(tuple(map(int,counts)));w=select(tuple(map(int,counts>0)))
    out,cert,_=minimum.audit(U,S,A,B)
    assert tuple(v)==tuple(w)==(0,5,3)and out[1][0]==2
    best=cert['7_0']['cover'][0]
    assert best==[2,11]
    Path('Counterexample.json').write_text(json.dumps(dict(edges=edges,greedy=v,minimum=best,adverse=int(counts.sum()))))
def main():
    counterexample()
    out=[['roster','rule','b','event','optimum','family_greedy','assignment_greedy','best_per_person','gap']]
    detail={}
    for tag in tags:
        for suffix in ['','_opposite']:
            base='calc/'+tag+suffix
            if not Path(base+'.json').exists():continue
            d=json.loads(Path(base+'.json').read_bytes())
            cert=json.loads(Path(base+'.proof').read_bytes())
            with np.load(base+'.npz')as f:A=f['A'];B=f['B']
            for t in range(6):
                W=np.vstack([np.count_nonzero(a&(1<<t),axis=2)for a in [A,B]]).T
                for u,(b,length)in enumerate([(4,8),(7,24)]):
                    opt=d['minima'][u][t]
                    lookup=cert[str(b)+'_'+str(t)]['cover']
                    o1=o2=best=0
                    for i,row in enumerate(W[:,:length].tolist()):
                        v=select(tuple(1 if x else 0 for x in row));w=select(tuple(row))
                        r=len(lookup.get(str(i),[]))
                        assert r<=min(len(v),len(w))
                        o1+=len(v);o2+=len(w);best+=min(len(v),len(w))
                    assert best>=opt
                    out.append([tag,'primary' if not suffix else 'opposite',b,t,opt,o1,o2,best,best-opt])
    with open('Greedy.csv','w',newline='')as f:csv.writer(f).writerows(out)
    x=np.array([r[4:]for r in out[1:]if r[1]=='primary'])
    print('Greedy checks',len(x),'equality',int((x[:,-1]==0).sum()),'largest',int(x[:,-1].max()))
if __name__=='__main__':main()

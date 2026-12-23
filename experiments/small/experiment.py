"""Auditor. No key file is read. The only hints are a prespecified stress experiment."""
import sys,os,json,csv,itertools,numpy as np
from pathlib import Path
sys.path.insert(0,os.getcwd())
from challenges import matrices,inputs,cases
from review import read,sha,names,sizes
import engine as eng
import policy23 as pol
def write(p,rows):
    with open(p,'w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def games(W,B,q):
    if len(W)<2:return (),(),(),[]
    T=eng.sets(W,q)
    common=set.intersection(*T.values())
    T=[T[k]-common for k in W]
    assert all(len(t)==q for t in T)and len(set.union(*T))==len(T)*q
    U=[sorted(z for z in t if B.X[z]<0)for t in T]
    s=tuple(q-c for c in W.values());u=tuple(map(len,U))
    y=tuple(sum(int(B.X[z]==1)for z in t)for t in T)
    assert min(y)>0 and sum(y)<=q and all(x<=v for x,v in zip(s,y))
    return s,u,y,U
def execute(n,q):
    N,Z=matrices(n,q);P=[np.argsort(z.ravel(),kind='stable').tolist()for z in Z];Y,J=inputs(n,q)
    masks=[];orders=[];proof=[];rows=[];projections=[]
    for t,r in enumerate(cases(n,q)):
        y=Y[r['run']].copy();j=J[r['run']].copy()
        for e,i,k,v in r['force']:y[e,i,k]=v;j[e,i,k]=59 if v else 46
        B=eng.Paid(y);pp=P.copy()
        for e,i,k in r.get('hints',[]):pp[e]=[i*y.shape[2]+k]+pp[e]
        k,nums=eng.collect(B,q,pp)
        base=B.X.copy();mask=base>=0;W=eng.crosses(base,q,k);F=eng.classify(W,N,q)
        s,u,cy,U=games(W,B,q);G=pol.labels(F.values());L=len(set(G))
        a,b,old=pol.evaluate(s,u,cy,G)
        assert a<=b and a<q and b<=q-1+(q-3)**2//8
        h=dict(tag=n,q=q,case=t,law=r['law'],stream=r['run'],faults=len(r['force']),k=k,initial=int(mask.sum()),v0=3*int(j[mask].sum()),
               worlds=len(W),outputs=L,A=a,B=b,unclipped=old)
        trace=dict(W={w.hex():c for w,c in W.items()},s=s,u=u,y=cy,g=G)
        for name in ('adaptive','prefix'):
            B.X[:]=base
            steps,idx=pol.act(s,u,cy,G,U,B,name=='prefix')
            trace[name]=steps;h[name]=len(steps);h['v_'+name]=3*int(j[B.X>=0].sum())
            orders.append(np.frombuffer(list(F.values())[idx],'i1'))
        if r['law']=='controlled':
            for i in range(q):
                d=r['side'];e=i*q if d else i;start=(2*e+d)*10
                z=pol.labels([f[start:start+10]for f in F.values()])
                ad,ba,pre=pol.evaluate(s,u,cy,z)
                projections.append(dict(case=t,panel=e,reverse=d,outputs=len(set(z)),pattern='.'.join(map(str,z)),double_pair=int(len(set(z))==2 and z.count(0)==2),A=ad,B=ba,unclipped=pre))
        proof.append(trace);rows.append(h);masks.append(np.packbits(mask.ravel()))
        if t%100==99:print(n,q,t+1,flush=True)
    p='proof/'+n+str(q)
    np.savez_compressed(p+'.npz',mask=masks,orders=orders)
    Path(p+'.json').write_text(json.dumps(proof,separators=(',',':')))
    if projections:write('Projections.csv',projections)
    print('finished',n,q,len(rows),len(projections),flush=True)
    return rows
if __name__=='__main__':
    assert all(sha(f)==h for f,h in read('Lock.json')['files'].items())
    rows=[r for n in names for q in sizes(n)for r in execute(n,q)]
    write('Trials.csv',rows)
    Path('Seal.json').write_text(json.dumps({p.as_posix():sha(p)for p in [Path('Trials.csv'),Path('Projections.csv'),*sorted(Path('proof').glob('*'))]},indent=2))

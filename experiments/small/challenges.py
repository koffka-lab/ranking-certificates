"""Construct only predeclared overlays from truth. No output-class filter."""
from pathlib import Path
import sys,os,json,csv,itertools
import numpy as np
sys.path.insert(0,os.getcwd())
from review import read,edges,names,sizes
def matrices(n,q):
    p='input/'+n;I=edges(q,read(p+'.json')['q'])
    with np.load(p+'_ranks.npz')as A:
        X=A['forward'][I];Z=A['backward'][I]
        orders=X.astype(int).sum(1)+Z.astype(int).sum(1).transpose(0,2,1)
        N=list(zip(X.argmin(-1),Z.argmin(-1)))
        return N,orders
def inputs(n,q):
    p='input/'+n;I=edges(q,read(p+'.json')['q'])
    with np.load(p+'_draws.npz')as D:return D['yes'][:,I],D['cost'][:,I]
def cases(n,q):
    return [r for suffix in ['plans','targets']for r in read('input/'+n+'_'+suffix+'.json')if r['q']==q]
def make(n):
    p='input/'+n;source=np.load(p+'_key.npz')['truth']
    out=[];report=[]
    for q in sizes(n):
        T=source[edges(q,read(p+'.json')['q'])];N,priority=matrices(n,q)
        for side in [0,1]:
            panels=[j*q if side else j for j in range(q)]
            M=[T[j].T if side else T[j]for j in panels]
            real,spare=[list(map(int,np.flatnonzero(M[0].any(1)==flag)))for flag in [1,0]]
            for L in ([3,4]if q==8 else [4]):
                tested=keep=0
                for lead in real:
                    mates=[int(np.flatnonzero(h[lead])[0])for h in M]
                    for rest in itertools.combinations(spare,L-1):
                        tested+=1;slots=(lead,)+rest;first=[];force=[];hints=[]
                        for i,(e,j)in enumerate(zip(panels,mates)):
                            pairs=[(j,v)if side else (v,j)for v in slots]
                            if q==8:choice=min(range(L),key=lambda h:(priority[e][pairs[h]],pairs[h]))
                            else:
                                choice=([0]*11+[1]*3+[2]*4+[3]*4)[i]
                                hints.append([e,*pairs[choice]])
                            first.append(choice)
                            if choice:force.append([e,*pairs[choice],1])
                        if len(set(first))!=L:continue
                        keep+=1
                        assert all(not T[e,x,y]for e,x,y,z in force)and len(force)<q
                        out.append(dict(q=q,run=0,law='natural_priority' if q==8 else 'controlled',side=side,slots=slots,force=force,hints=hints,first=first))
                report.append([n,q,side,L,tested,keep])
    Path(p+'_targets.json').write_text(json.dumps(out,separators=(',',':')))
    print(report)
    return report
if __name__=='__main__':
    with open('Search.csv','w',newline='')as o:
        w=csv.writer(o);w.writerow(['cohort','views','right','slots','tested','retained'])
        for n in names:w.writerows(make(n))

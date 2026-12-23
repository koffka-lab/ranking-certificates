"""Simulator only. Use hidden assignments to construct challenges. No filtering by outputs."""
import numpy as np,sys,os,json,itertools,math
from pathlib import Path
sys.path.insert(0,os.getcwd())
def tags():return ['gait%02d'%i for i in range(16)]
def ranksets(tag):
    with np.load('input/'+tag+'_ranks.npz')as z:
        a=z['left'];b=z['right']
    n,m=a.shape[2:]
    score=a.astype('i4').sum(1)+b.astype('i4').sum(1).transpose(0,2,1)
    ords=score*(n*m)+np.arange(n*m).reshape(n,m)
    return a,b,ords
def generate(tag):
    A,B,order=ranksets(tag);T=np.load('input/'+tag+'_key.npz')['truth']
    q=8;g=np.random.default_rng(18808+tags().index(tag));jobs=[];screen=[]
    def add(mode,seq,r,side=-1):
        assert 0<len(seq)<8 and len(set(seq))==len(seq)
        jobs.append(dict(law=mode,rep=r,side=side,force=[[int(i),int(j),int(k),int(not T[i,j,k])]for i,j,k in seq]))
    for rep in range(8):
        for law in ['spread','one']:
            p=g.permutation(64);seq=[]
            for i in range(7):
                e=p[0] if law=='one'else p[i]
                while True:
                    x,y=g.choice(np.argwhere(T[e]==(i%2)))
                    if (e,x,y)not in seq:break
                seq.append((e,x,y))
            add(law,seq,rep)
        v=int(g.integers(q));x=g.choice(np.flatnonzero(T[8*v].any(1)))
        add('linked',[(8*v+j,x,T[8*v+j,x].argmax()) for j in g.permutation(8)[:7]],rep)
        j=int(g.integers(q));m=g.choice(np.flatnonzero(T[j].any(0)))
        spare=np.flatnonzero(~T[j].any(0));rows=np.array([T[e,:,m].argmax()for e in range(j,64,8)])
        cost=order[np.arange(j,64,8),rows][:,spare]//(T.shape[1]*T.shape[2])
        z=spare[cost.sum(0).argmin()];seq=[]
        for h in g.permutation(8)[:4]:seq.extend([(8*h+j,rows[h],z),(8*h+j,rows[h],m)])
        add('redirect',seq[:7],rep)
    for side in [0,1]:
        edges=np.arange(0,64,8) if side else np.arange(8)
        X=T[edges];U=order[edges]
        if side:X=X.transpose(0,2,1);U=U.transpose(0,2,1)
        real=np.flatnonzero(X[0].any(1));extra=np.flatnonzero(~X[0].any(1))
        partner=X[:,real].argmax(2).T
        V=U[np.arange(8),:,partner]
        for d in [3,4]:
            total=len(real)*math.comb(len(extra),d-1)
            tried=kept=0;seen=set()
            while tried<min(total,100000)and kept<6:
                a=int(g.integers(len(real)));s=(int(real[a]),*sorted(map(int,g.choice(extra,d-1,replace=False))))
                if s in seen:continue
                seen.add(s);tried+=1
                first=V[a][:,s].argmin(axis=1)
                if len(set(first))!=d:continue
                cells=[]
                for i,j in enumerate(first):
                    if j:
                        x,y=s[j],partner[a,i]
                        cells.append((edges[i],y,x)if side else (edges[i],x,y))
                assert all(not T[e,x,y]for e,x,y in cells)
                add('priority'+str(d),cells,kept,side);kept+=1
            screen.append([side,d,total,tried,kept])
    Path('input/'+tag+'_plans.json').write_text(json.dumps(dict(jobs=jobs,screen=screen),separators=(',',':')))
    print(tag,len(jobs),screen,flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]or tags():generate(t)

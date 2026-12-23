"""Post hoc checks using only existing shuffled paid transcripts and rank arrays.
All identities and truth-based changes are used only to evaluate a frozen decision.
The minimum-disagreement comparator has no access to the key or to the final answers.
"""
from pathlib import Path
import json,csv,hashlib
import numpy as np
from collections import Counter
root=Path(__file__).resolve().parent/'large'
def read(f):return json.loads((root/f).read_bytes())
ii,jj=np.triu_indices(7,1)
def sig(H):return np.sign(H[...,ii]-H[...,jj])
def inspect(tag):
    for f,h in read(f'proof/{tag}.seal').items():assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
    w=read(f'proof/{tag}.json')
    jobs=read(f'input/{tag}_plans.json')['jobs']
    T=np.load(root/f'input/{tag}_key.npz')['truth'].astype(bool)
    k=int(T[0].sum())
    with np.load(root/f'input/{tag}_ranks.npz') as z:
        F=z['left'].argmin(3);B=z['right'].argmin(3)
    def hits(t):
        h=np.stack([np.take_along_axis(t[:,None],F[...,None],3).sum((2,3)),np.take_along_axis(t.transpose(0,2,1)[:,None],B[...,None],3).sum((2,3))],axis=1)
        return h.reshape(128,7)
    H=hits(T);pan=sig(H);pool=sig(H.sum(0))
    def score(t):
        h=hits(t);return sig(h).tobytes(),sig(h.sum(0)).tobytes()
    gold=score(T)
    ptr=np.arange(T.size).reshape(T.shape)
    ids=[];tests=[];panels=[]
    for side in range(2):
        for view in range(8):
            e=8*np.arange(8)+view if side else 8*view+np.arange(8)
            a=T[e].transpose(0,2,1) if side else T[e]
            old=np.flatnonzero(a[0].any(1));new=np.flatnonzero(~a[0].any(1))
            u=np.repeat(old,len(new))[:,None];v=np.tile(new,len(old))[:,None]
            y=a.argmax(2)[:,u[:,0]].T
            x1,x2=(y,u) if side else (u,y)
            z1,z2=(y,v) if side else (v,y)
            arr=np.c_[ptr[e,x1,x2],ptr[e,z1,z2]]
            ids.append(arr)
            def one(x,y):
                return np.stack([F[e,:,x]==y[...,None],B[e,:,y]==x[...,None]],axis=2).reshape(-1,16,7)
            delta=one(z1,z2).astype(int)-one(x1,x2)
            j=(2*e[:,None]+[0,1]).ravel()
            s=sig(H[j]+delta);r=sig(H.sum(0)+delta.sum(1))
            panels.append((j,(s!=pan[j]).any(-1),(s*pan[j]<0).any(-1)))
            tests.append(np.stack([(s!=pan[j]).any((1,2)),(r!=pool).any(1),(s*pan[j]<0).any((1,2)),(r*pool<0).any(1)],1))
    ids=np.concatenate(ids);tests=np.concatenate(tests);tot=Counter()
    assert len(ids)==8*k*(T.shape[1]+T.shape[2]-2*k)
    assert T.ravel()[ids[:,:8]].all() and not T.ravel()[ids[:,8:]].any()
    old=next(r for r in csv.DictReader((root/'Boundary.csv').open()) if r['tag']==tag)
    assert tuple(tests.sum(0))==tuple(int(old[n]) for n in ('panels_different','pooled_different','panels_reversal','pooled_reversal'))
    with np.load(root/f'proof/{tag}.npz')as z:K=z['mask'];out=z['output']
    assert len(w)==len(jobs)==len(K)
    def unpack(key):
        slots=np.frombuffer(bytes.fromhex(key),'u1').reshape(16,k)
        mat=np.zeros_like(T)
        for l in range(8):
            for r in range(8):mat[l*8+r,slots[l],slots[r+8]]=1
        return mat
    outrows=[]
    for num,(job,row) in enumerate(zip(jobs,w)):
        base=np.unpackbits(K[num])[:T.size].reshape(T.shape).astype(bool)
        answers=T.copy()
        for e,i,j,b in job['force']:answers[e,i,j]=b
        costs=row['W'];best=min(costs.values());keys=sorted(x for x in costs if costs[x]==best)
        scored={}
        for key,c in costs.items():
            m=unpack(key)
            assert ((answers!=m)&base).sum()==c
            scored[key]=score(m)
        for mode,name in enumerate(('panel','pooled')):
            opt={scored[x][mode] for x in keys}
            fixed=scored[keys[0]][mode]!=gold[mode]
            vals={v[mode]for v in scored.values()}
            assert gold[mode]in vals and len(vals)==len(set(row[name]['g']))
            paid=base.copy()
            for e,i,j,b in row[name]['adaptive']:
                assert not paid[e,i,j] and b==answers[e,i,j]
                paid[e,i,j]=True
            err=paid&(answers!=T)
            dist=int(err.sum())+(paid.astype('i1')-2*err.astype('i1')).ravel()[ids].sum(1)
            good=tests[:,mode]
            assert not ((dist<=7)&good).any()
            change=(dist==8)&good; rev=(dist==8)&tests[:,mode+2]
            for flag in [change,rev]:
                if flag.any():
                    x=np.flatnonzero(flag)[0];other=T.copy()
                    other.ravel()[ids[x]]^=True
                    assert int(((other!=answers)&paid).sum())==8 and score(other)[mode]!=gold[mode]
                    if flag is rev:
                        Z=hits(other)
                        assert ((sig(Z)*pan<0).any() if mode==0 else (sig(Z.sum(0))*pool<0).any())
            details={}
            if name=='panel':
                d=np.zeros(128,bool);v=d.copy();ind=0
                for loc,ch,fl in panels:
                    sel=dist[ind:ind+len(ch)]<=8
                    d[loc]|=ch[sel].any(0);v[loc]|=fl[sel].any(0)
                    ind+=len(ch)
                assert ind==len(dist)
                details=dict(directions=int(d.sum()),reversals=int(v.sum()),samePool=int(tests[dist<=8,1].any()),sameRev=int(tests[dist<=8,3].any()))
            else:details=dict(directions=0,reversals=0,samePool=0,sameRev=0)
            item=dict(**details,roster=tag,design='ordinary' if num<32 else 'target',case=num,output=name,law=job['law'],trials=1,wrong=int(fixed),disputed=int(len(vals)>1),conflict=int(len(opt)>1),unanimousWrong=int(len(opt)==1 and fixed),allBestWrong=int(gold[mode]not in opt),uniqueBoardWrong=int(len(keys)==1 and fixed),extra=int(change.any()),strict=int(rev.any()),noQueryExtra=int(change.any()and len(vals)==1),asked=len(row[name]['adaptive']),scanned=len(ids))
            outrows.append(item)
    return outrows
def run():
    data=[r for i in range(16) for r in inspect(f'gait{i:02d}')]
    assert len(data)==2*887
    report={}
    for mode in ('panel','pooled'):
        for design in ('ordinary','target'):
            a=[r for r in data if r['output']==mode and r['design']==design]
            rec={n:sum(r[n] for r in a) for n in [f for f in a[0] if f not in ('roster','design','case','output','law')]}
            for n in ('wrong','extra','strict','unanimousWrong'):
                rec[n+'Rosters']=len({r['roster'] for r in a if r[n]})
            report[mode+'_'+design]=rec
    assert sum(r['disputed']for r in data)==356
    for f,rows in [('Sensitivity.csv',data)]:
        with open(f,'w',newline='')as file:
            wr=csv.DictWriter(file,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
    Path('Sensitivity.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
if __name__=='__main__':run()

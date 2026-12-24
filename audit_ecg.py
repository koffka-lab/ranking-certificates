"""Blind ranking audit on the shuffled nine-view ECG rosters and simulated replies."""
import collections, csv, json, hashlib, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import acquisition as ac, policy, tie_rule, check_ecg

Q=9
K=8
def orders(T,N):
    h=np.stack([(x[:,None,:,:] & (np.arange(12)==n[:,:,:,None])).sum((2,3))
                for x,n in ((T,N[:,0]),(T.transpose(0,2,1),N[:,1]))],axis=1).reshape(-1,5)
    i,j=np.triu_indices(5,1)
    pooled=h.sum(0,keepdims=True)
    def signs(t):return np.sign(t[:,i]-t[:,j]).astype('i1')
    s=signs(h)
    return [s.tobytes(),signs(pooled).tobytes()]+[r.tobytes()for r in s[:18]]


def reconstruct(B,P,N):
    k,_=ac.collect(B,Q,P)
    W=ac.crosses(B.X,Q,k)
    if not W:
        return [],((),(),(),[])
    maps=[]
    targets=[]
    for key,cost in W.items():
        X=np.zeros_like(B.X,dtype=bool)
        cells=set()
        for e,pairs in enumerate(ac.maps(key,Q)):
            for a,b in pairs:
                cells.add((e,a,b))
                X[e,a,b]=True
        assert np.count_nonzero((B.X>=0)&(B.X!=X))==cost
        maps.append(cells)
        targets.append(orders(X,N))
    common=set.intersection(*maps)
    parts=[z-common for z in maps]
    assert len(W)==1 or (all(len(z)==Q for z in parts) and len(set.union(*parts))==Q*len(parts))
    s=tuple(Q-c for c in W.values())
    y=tuple(sum(int(B.X[t]==1) for t in z)for z in parts)
    free=[sorted(t for t in z if B.X[t]<0)for z in parts]
    return targets,(s,tuple(map(len,free)),y,free)


def realized(s,u,y,g,C,B):
    start=B.X.copy()
    counts=[]
    for name in ('optimal','indexed','weighted','fixed'):
        B.X[:]=start
        if name in ('optimal','fixed'):
            seq,idx=policy.act(s,u,y,g,C,B,name=='fixed')
            count=len(seq)
        else:
            r=s
            sample=[list(x) for x in C]
            count=0
            while policy.conflict(r,g):
                j=tie_rule.choose(r,tuple(map(len,sample)),g,name=='weighted')
                bit=B.ask(sample[j].pop(0))
                r=policy.step(r,j,bit)
                count+=1
            idx=next(i for i,t in enumerate(r) if t)
        assert (B.X>=0).sum()-(start>=0).sum()==count
        counts.append((count,idx))
    B.X[:]=start
    return counts


def simulate(path,output):
    files=sorted(path.glob('roster*.npz'))
    assert files and not output.exists() and not output.is_relative_to(HERE)
    output.mkdir(parents=True)
    profiles=collections.Counter()
    totals=collections.defaultdict(collections.Counter)
    boundary=collections.defaultdict(collections.Counter)
    by_roster=collections.defaultdict(collections.Counter)
    for roster,file in enumerate(files):
        with np.load(file)as z:
            R,T,L=z['rank'],z['truth'],z['left']
            eligible=int(z['eligible'])
        assert len(files)==eligible//K and T.shape==(81,12,12)
        N=R.argmin(-1)
        ref=orders(T,N)
        p=(R[:,0].sum(1)+R[:,1].sum(1).transpose(0,2,1))
        normal=[np.argsort(a.ravel(),kind='stable').tolist()for a in p]
        rng=np.random.default_rng(281609+roster)
        for person in range(K):
            h=int(np.flatnonzero(L==person)[0])
            spare=rng.permutation(np.flatnonzero(L>=K))
            cols=rng.permutation(Q)
            for change in range(11):
                if change==0 and person:continue
                answers=T.copy()
                priorities=normal.copy()
                for j,e in enumerate(cols):
                    b=int(T[e,h].argmax())
                    if change==10:
                        a=int(spare[j]) if j<4 else h
                        answers[e,a,b]=True
                        priorities[e]=[12*a+b]+normal[e]
                    elif j<change:
                        answers[e,h,b]=False
                        answers[e,spare[0],b]=True
                assert np.count_nonzero(T!=answers)==(4 if change==10 else 2*change)
                B=ac.Paid(answers)
                cases,(s,u,y,C)=reconstruct(B,priorities,N)
                initial=int((B.X>=0).sum())
                if change==10:
                    assert sorted(s)==[1,1,1,1,5] and s==y and all(x+v==9 for x,v in zip(s,u))
                if change<10:
                    info=boundary[change]
                    info.update(n=1,initial=initial,paid_errors=int(((B.X>=0)&(B.X!=T)).sum()))
                    for idx,name in enumerate(('panel','pooled')):
                        decision={f[idx] for f in cases}
                        if len(decision)!=1:info[name+'_open']+=1
                        elif ref[idx] in decision:info[name+'_right']+=1
                        else:info[name+'_false']+=1
                if 4<change<10:continue
                if not cases:
                    raise ValueError("Abstained on a bounded control. Check the supplied archive.")
                assert ref in cases
                for j,values in enumerate(zip(*cases)):
                    target=('challenge' if change==10 else 'bounded')+'_'+('panel'if j==0 else 'pooled'if j==1 else 'direction')
                    t=totals[target]
                    per=by_roster[roster,target]
                    t.update(n=1,initial=initial,multiple=int(len(s)>1))
                    per.update(n=1,initial=initial)
                    g=policy.labels(values)
                    if len(set(g))==1:continue
                    k=' '.join('/'.join(map(str,row))for row in zip(s,u,y,g))
                    profiles[target,k]+=1
                    d=check_ecg.check(s,u,y,g)
                    obs=realized(s,u,y,g,C,B)
                    assert all(values[i]==ref[j] and cost<=limit for (cost,i),limit in zip(obs,d))
                    a,b,c,f=d
                    x,i,w,v=[e[0]for e in obs]
                    row=dict(disputed=1,A=a,indexed=b,weighted=c,B=f,index_loss=int(b>a),weight_loss=int(c>a),
                             actual=x,actual_index=i,actual_weight=w,actual_fixed=v,
                             exact_less=int(x<w),exact_more=int(x>w))
                    t.update(row)
                    per.update(row)
        print('audited',roster+1,flush=True)
    def write(name,fields,rows):
        with (output/name).open('w',newline='',encoding='ascii')as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(fields.split())
            w.writerows(rows)
    write('ecg_profiles.csv','target weight_capacity_positives_class frequency',
          [(t,k,n) for (t,k),n in sorted(profiles.items())])
    fields='n initial multiple disputed A indexed weighted B index_loss weight_loss actual actual_index actual_weight actual_fixed exact_less exact_more'
    write('ecg_audits.csv','target '+fields,[[t]+[r[k] for k in fields.split()]for t,r in sorted(totals.items())])
    fields='n initial paid_errors panel_right panel_open panel_false pooled_right pooled_open pooled_false'
    write('ecg_boundary.csv','redirected '+fields,[[m]+[r[k] for k in fields.split()]for m,r in sorted(boundary.items())])
    assert all(not r['panel_false'] and not r['pooled_false'] for m,r in boundary.items() if m<=4)
    fields='n initial disputed A indexed weighted B index_loss weight_loss actual actual_index actual_weight actual_fixed'
    write('rosters.csv','block target '+fields,[[i,t]+[r[k]for k in fields.split()]for (i,t),r in sorted(by_roster.items())])
    print('PASS',len(files),'rosters',len(profiles),'profile bins')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    simulate(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())

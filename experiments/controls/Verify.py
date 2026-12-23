"""Reconstruct the post hoc gait controls from the same frozen records.
No new registration, answers or recognition models. Requires Python 3.12 and NumPy.
Default verifies saved outputs. --save writes new derived tables before checking.
"""
import csv, json, sys, hashlib
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np

assert __debug__
out=Path(__file__).resolve().parent
root=out.parent/'large'
ii,jj=np.triu_indices(7,1)
def signs(x):
    return np.sign(x[...,ii]-x[...,jj]).astype('i1')
def labels(y):
    keys={}
    return tuple(keys.setdefault(r.tobytes(),len(keys)) for r in y)
def slots(h):
    return np.frombuffer(bytes.fromhex(h),'u1').astype(int).reshape(16,-1)

@lru_cache(None)
def interval(state):
    # State entries are (output label, live weight, remaining questions). Work
    # at the level of one candidate slot per singleton question.
    if len({g for g,w,u in state}) <= 1:
        return (0,0)
    options=[]
    for q,(_,w,u) in enumerate(state):
        if not u:continue
        branches=[]
        for reply in [0,1]:
            new=[]
            for ix,(cls,weight,cap) in enumerate(state):
                rem=weight-int((ix==q)!=reply)
                if rem>0:new.append((cls,rem,cap-int(ix==q)))
            assert new
            branches.append(interval(tuple(sorted(new))))
        options.append([1+max(lim) for lim in zip(*branches)])
    assert options
    return min(x[0] for x in options),max(x[1] for x in options)

def gamut(y):
    h=y.max(axis=1,keepdims=True)==y
    return [int(np.all(h==h[0])),int(np.all(signs(y)==signs(y[:1])))]

def roster(t):
    name='gait%02d'%t
    for k,digest in json.loads((root/'proof'/(name+'.seal')).read_bytes()).items():
        assert hashlib.sha256((root/k).read_bytes()).hexdigest()==digest
    data=json.loads((root/'proof'/(name+'.json')).read_bytes())
    with np.load(root/'input'/(name+'_ranks.npz'))as q:
        fwd=(q['left']==1).transpose(0,2,3,1)
        rev=(q['right']==1).transpose(0,3,2,1)
    credit=fwd.astype('i2')+rev
    idx=np.arange(64)[:,None]
    def raw(s):
        return np.repeat(s[:8],8,axis=0),np.tile(s[8:],(8,1))
    @lru_cache(None)
    def totals(h):
        a,b=raw(slots(h))
        return np.stack([v[idx,a,b].sum(axis=1) for v in (fwd,rev)],axis=1)

    @lru_cache(None)
    def all_moves(h):
        # Build a score matrix between all slots in one view and all people
        # on the opposite side. Replace each used slot by every unused slot.
        X=slots(h); K=X.shape[1]
        T=totals(h).sum((0,1))
        possible=[T[None]]
        for side in (0,1):
            for j in range(8):
                V=X[j+8*side]
                n=credit.shape[1+side]
                M=np.zeros((n,K,7),np.int16)
                for b in range(8):
                    mat=credit[8*j+b] if side==0 else credit[8*b+j].swapaxes(0,1)
                    M+=mat[:,X[b+8*(1-side)]]
                spare=np.delete(np.arange(n),V)
                diff=M[spare]-M[V,np.arange(K)]
                possible.append(T+diff.reshape(-1,7))
        Y=np.vstack(possible)
        assert len(Y)==1+K*8*(credit.shape[1]+credit.shape[2]-2*K)
        return gamut(Y)

    rows=[];examples=[]
    for ix,rec in enumerate(data):
        W=list(rec['W']);k=rec['k'];n=len(W)
        o=dict(roster=t+1,run=ix+1,design='ordinary'if ix<32 else'targeted',assignments=n,initial=rec['initial'])
        if n==1:
            assert rec['panel']['A']==rec['pooled']['A']==0
            for x in ['panel','pooled']:
                o.update({x+'_classes':1,x+'_min':0,x+'_max':0})
            rows.append(o)
            continue
        world=np.stack([totals(h)for h in W]);H=world.sum((1,2))
        # Align the hypotheses on an unchanged view before isolating the person.
        S=np.stack([slots(h)for h in W])
        anchor=next(i for i in range(16) if np.all(np.sort(S[:,i])==np.sort(S[0,i])))
        aligned=np.stack([m[:,m[anchor].argsort()]for m in S])
        [(v,p)]=np.argwhere((aligned!=aligned[0]).any(axis=0))
        assert len(np.unique(aligned[:,v,p]))==n and (aligned.shape[2]==k)
        a,b=raw(aligned[0]);which=np.arange(8)*8+(v-8) if v>=8 else 8*v+np.arange(8)
        fixed=H[0]-credit[which,a[which,p],b[which,p]].sum(0)
        assert np.all((H-fixed>=0)&(H-fixed<=16))
        gaps=np.diff(np.sort(fixed))
        o['gap_top']=int(gaps[-1]>16);o['gap_order']=int(min(gaps)>16)
        o['move_top'],o['move_order']=all_moves(min(W))
        # Independent panel choices, with both directions under one choice.
        A=world.sum(axis=2)
        margins=A[:,:,:,None]-A[:,:,None,:]
        lo=margins.min(axis=0).sum(axis=0);hi=margins.max(axis=0).sum(axis=0)
        o['relax_order']=int((np.sign(lo)==np.sign(hi)).all())
        # On these records every full winner is unique. The lower bound
        # must be strictly positive against every different system.
        assert np.all((H==H.max(axis=1,keepdims=True)).sum(axis=1)==1)
        o['relax_top']=int(np.any((lo>0).sum(axis=1)==6))
        o['exact_top'],o['exact_order']=gamut(H)
        for tag in ['top','order']:
            assert o['gap_'+tag]<=o['relax_'+tag]<=o['exact_'+tag]
            assert o['move_'+tag]<=o['exact_'+tag]
        for key,ungrouped in [('panel',world),('pooled',H)]:
            g=labels(signs(ungrouped))
            old=rec[key]
            assert np.array_equal(np.equal.outer(g,g),np.equal.outer(old['g'],old['g']))
            s=tuple(sorted(zip(g,rec['s'],rec['u'])))
            mn,mx=interval(s)
            assert mn==old['A'] and mn<=mx<=sum(rec['s'])-1
            o.update({key+'_classes':len(set(g)),key+'_min':mn,key+'_max':mx})
        if t==0 and ix in (43,44):
            j=1;z=6
            deltas=A[:,:,j]-A[:,:,z]
            varying=np.ptp(deltas,axis=0)>0
            base=int(deltas[0,~varying].sum())
            values=deltas[:,varying]
            assert np.array_equal(base+values.sum(1),H[:,j]-H[:,z])
            assert (base+values.min(0).sum(),base+values.max(0).sum())==(lo[j,z],hi[j,z])
            examples.append(dict(panels=(np.flatnonzero(varying)+1).tolist(),invariant=base,
                signed=values.tolist(),run=ix+1,candidates=n,initial=rec['initial'],M=H.tolist(),
                gaps=(H[:,j]-H[:,z]).tolist(),lower=int(lo[j,z]),upper=int(hi[j,z]),
                adaptive=rec['pooled']['A'],batch=rec['pooled']['B'],weights=rec['s'],capacity=rec['u']))
        rows.append(o)
    return rows,examples

def summary(rows):
    info={}
    for k in ['ordinary','targeted','combined']:
        v=[r for r in rows if k=='combined'or r['design']==k]
        a=[r for r in v if r['assignments']>1]
        z=dict(total=len(v),ambiguous=len(a),sizes=dict(Counter(str(r['assignments']) for r in a)))
        for tag in ['gap','move','relax','exact']:
            z[tag]=[sum(r[tag+'_'+s]for r in a)for s in ['top','order']]
        for key in ['panel','pooled']:
            z[key]=[sum(r[key+'_classes']>1 for r in v),
                    sum(1<r[key+'_classes']<r['assignments']for r in v),
                    sum(r[key+'_min']<r[key+'_max']for r in v),
                    sum(r[key+'_min']for r in v),sum(r[key+'_max']for r in v)]
        z['joint_only']=[[r['roster'],r['run']]for r in a if r['exact_order']>r['relax_order']]
        z['affected_rosters']=sorted({r['roster']for r in a if r['exact_order']>r['move_order']})
        info[k]=z
    return info
if __name__=='__main__':
    rows=[];examples=[]
    for t in range(16):
        x,y=roster(t);rows.extend(x);examples.extend(y)
    info=summary(rows);info['examples']=examples
    print(json.dumps(info))
    z=info['combined']
    assert z['total']==887 and z['ambiguous']==459
    assert [z[s]for s in ('gap','move','relax','exact')]==[[455,370],[459,370],[459,451],[459,452]]
    assert z['joint_only']==[[1,44]]and z['affected_rosters']==[1,3,16]
    assert z['panel']==[349,201,165,1904,2197] and z['pooled']==[7,7,4,41,49]
    assert info['ordinary']['panel'][2]==info['ordinary']['pooled'][2]==0
    assert examples[0]['gaps']==[-6,-1,-6,-6] and (examples[0]['lower'],examples[0]['upper'])==(-7,1)
    assert examples[1]['gaps']==[1,-6,1]and examples[1]['adaptive']==7
    assert examples[0]['signed']==[[-11,16,0,10,-2,11],[-10,17,2,9,0,11],[-11,16,0,9,-1,11],[-11,16,0,9,-2,12]]
    assert examples[0]['panels']==[2,3,4,5,6,7] and examples[0]['invariant']==-30
    assert examples[1]['batch']==10 and [examples[1][k]for k in ('lower','upper')]==[-6,1]
    assert info['ordinary']['sizes']=={'2':84} and info['targeted']['sizes']=={'3':192,'4':183}
    assert info['ordinary']['panel']==[77,0,0,293,293] and info['targeted']['panel']==[272,201,165,1611,1904]
    assert info['ordinary']['pooled']==[0,0,0,0,0] and info['targeted']['pooled']==[7,7,4,41,49]
    p=out/'Controls.csv';f=out/'Summary.json'
    keys=list(dict.fromkeys(k for r in rows for k in r))
    if '--save'in sys.argv:
        with p.open('w',newline='')as s:
            w=csv.DictWriter(s,fieldnames=keys);w.writeheader();w.writerows(rows)
        f.write_text(json.dumps(info,indent=2))
    with p.open(newline='')as s:
        assert list(csv.DictReader(s))==[{k:str(r.get(k,''))for k in keys}for r in rows]
    assert json.loads(f.read_bytes())==info
    print('PASS controls, scheduling depths and paired illustrations for all 887 gait audits')

"""Exhaustive reference for the ECG decision games, plus an aggregated replay."""
import collections
import csv
from functools import lru_cache
import itertools
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import policy, tie_rule, certificates


@lru_cache(None)
def depths(s,u,g):
    if len({g[j] for j,v in enumerate(s) if v})<=1:
        return (0,0,0)
    options={}
    for i,w in enumerate(s):
        if not w or not u[i]:
            continue
        branch=[]
        for b in (True,False):
            r=tuple(max(0,t-int((j==i)!=b)) for j,t in enumerate(s))
            v=tuple(t-int(i==j) if r[j] else 0 for j,t in enumerate(u))
            branch.append(depths(r,v,g))
        options[i]=[1+max(z) for z in zip(*branch)]
    return (min(v[0] for v in options.values()),
            options[tie_rule.choose(s,u,g,False)][1],
            options[tie_rule.choose(s,u,g,True)][2])


def check(s,u,y,g):
    a,indexed,weighted=depths(s,u,g)
    b=sum(policy.fixed(s,u,g))
    assert policy.adaptive(s,u,y,g)[0]==a and a<=min(indexed,weighted,b)
    grouped=tuple(tuple((s[i],u[i],y[i]) for i in range(len(s)) if g[i]==c)
                  for c in sorted(set(g)))
    state=certificates.canonical(grouped)
    assert (a,b)==(certificates.search(state)[0],certificates.batch_search(state))
    assert indexed==certificates.indexed_depth(list(zip(s,u,y,g)),g)
    return (a,indexed,weighted,b)


def replay(name,development=False):
    result=collections.defaultdict(collections.Counter)
    with (HERE/name).open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            x=tuple(tuple(map(int,k.split('/'))) for k in row['weight_capacity_positives_class'].split())
            a,i,w,b=check(*zip(*x))
            n=int(row['frequency'])
            result[row['target']].update(disputed=n,A=a*n,indexed=i*n,weighted=w*n,
                B=b*n,index_loss=n*(i>a),weight_loss=n*(w>a))
    for target,r in sorted(result.items()):
        if development:
            assert not r['weight_loss']
        print(target,dict(r))
    return result


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    replay('profiles.csv',True)
    assert check((1,1,1,1,5),(8,8,8,8,4),(1,1,1,1,5),(0,0,0,1,1))==(7,8,8,7)
    r=replay('ecg_profiles.csv')
    with (HERE/'ecg_audits.csv').open() as f:
        seen=set()
        for row in csv.DictReader(f):
            t=row['target']
            seen.add(t)
            for k in ('disputed','A','indexed','weighted','B','index_loss','weight_loss'):
                assert int(row[k])==r[t][k],(t,k)
        assert set(r)==seen
    print('PASS independent depth checks. Realized costs and stress counts are aggregate inputs.')

"""Secondary check of the best and worst tie choices, using only public bins."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from certificates import canonical,search


def limits():
    losses=defaultdict(Counter)
    with (ROOT/'ecg_profiles.csv').open() as f:
        for row in csv.DictReader(f):
            x=[tuple(map(int,cell.split('/'))) for cell in row['weight_capacity_positives_class'].split()]
            groups=defaultdict(list)
            for s,u,y,g in x:
                groups[g].append((s,u,y))
            state=canonical(groups.values())
            a,b,w=search(state)
            n=int(row['frequency'])
            losses[row['target']].update(best=n*(a<b),worst=n*(a<w))
            if a<b:
                assert state==(((1,8),(1,8),(1,8)),((1,8),(5,4)))
                assert (a,b,w)==(7,8,8)
    for key in sorted(losses):
        print(key,dict(losses[key]))
        assert losses[key]['best']=={'challenge_pooled':1,'challenge_direction':9}.get(key,0)
    with (ROOT/'ecg_boundary.csv').open() as f:
        rows=list(csv.DictReader(f))
        assert [int(r['redirected']) for r in rows]==list(range(10))
        for r in rows:
            for name in ['panel','pooled']:
                assert sum(int(r[name+'_'+tag]) for tag in ('right','open','false'))==int(r['n'])
                if int(r['redirected'])<=4:
                    assert not int(r[name+'_false'])
    print('PASS tie limits and arithmetic on reported boundary aggregates')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    limits()

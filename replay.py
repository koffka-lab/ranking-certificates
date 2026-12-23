"""Recalculate worst-case costs from anonymous frequency tables and check totals."""
from pathlib import Path
from collections import Counter, defaultdict
from csv import DictReader
from certificates import (canonical, closed_form, batch_search, indexed_depth,
                          search, sufficient)
from policy import evaluate

ROOT = Path(__file__).resolve().parent


def read(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as f:
        return list(DictReader(f))


def replay():
    groups = defaultdict(Counter)
    for row in read("profiles.csv"):
        freq = int(row['frequency'])
        candidates = [tuple(map(int, v.split('/'))) for v in
                      row['weight_capacity_positives_class'].split()]
        s,u,y,g = zip(*candidates)
        bins = [[v[:3] for v in candidates if v[3]==k] for k in sorted(set(g))]
        state = canonical(bins)
        optimum, best, worst = search(state)
        indexed = indexed_depth(candidates,g)
        batch = batch_search(state)
        assert (optimum,batch) == closed_form(bins) == evaluate(s,u,y,g)[:2]
        assert optimum <= best <= indexed <= worst
        if sufficient(state):
            assert optimum == worst
        for key,value in [('n',1),('A',optimum),('indexed',indexed),
                          ('best',best),('adverse',worst),('batch',batch),
                          ('loss',indexed>optimum),('covered',sufficient(state)),
                          ('adverse_loss',worst>optimum)]:
            groups[row['target']][key] += value*freq
    expected = {
        'gait_panel': (349,1904,1904,1904,0,0),
        'gait_pooled': (7,41,41,41,0,0),
        'walk8': (18,78,78,78,0,0),
        'eye8': (157,1001,1001,1001,0,0),
        'eye22': (329,6597,6597,6632,0,35),
        'eye22_single': (2405,37986,38048,38324,62,244)
    }
    assert groups.keys() == expected.keys()
    for target,record in groups.items():
        assert tuple(record[k] for k in ('n','A','indexed','adverse','loss','adverse_loss')) == expected[target]
        assert record['best']==record['A']
        print(target,dict(record))
    assert groups['gait_panel']['covered']==270
    return groups


def check_tables(summary):
    def totals(rows, keys):
        return tuple(sum(int(r[k]) for r in rows) for k in keys)
    for name,observed in [('panel',(1180,1171,1146,1238,512,47)),
                          ('pooled',(15,13,13,19,9,7))]:
        rows = [r for r in read('gait.csv') if r['target']==name]
        values = summary['gait_'+name]
        assert totals(rows,['audits','initial'])==(887,14780587)
        assert totals(rows,['disputed','optimal_depth','count_depth','batch_size']) == tuple(
            values[k] for k in ('n','A','indexed','batch'))
        assert totals(rows,['optimal_used','count_used','coordinate_used',
                             'fixed_used','lost_at_eight','strict_reversal'])==observed
    for control,values in [('gap',(455,370)),('move',(459,370)),
                           ('relax',(459,451)),('exact',(459,452))]:
        rows = [r for r in read('controls.csv') if r['check']==control]
        assert totals(rows,['ambiguous','winner','order']) == (459,*values)
    for row in read('swaps.csv'):
        x,y,z,n = [int(row[k]) for k in ('both','refinement_only','split_only','neither')]
        assert x+y+z+n==int(row['settings'])==10920
        print(row['target'], 'split', x+z, 'refined', x+y, 'difference', y-z)
    print("Aggregate checks passed. Realized counts are tabulated inputs.")


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    check_tables(replay())

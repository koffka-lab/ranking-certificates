"""Offline regression checks and public aggregate reconciliation.

Synthetic cases exercise the algorithms. The CSV checks verify arithmetic,
not empirical provenance. Use grouping_replay.py with controlled inputs
for the latter.
"""
from collections import Counter
import csv
from itertools import product
from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import acquisition as ac
from grouping import majority, supports, cap_check


def reconstruction_tests():
    for size in (256, 257):
        T = np.zeros((4, size, size), bool)
        T[:, -1, -1] = True
        b = ac.Paid(T)
        k, _ = ac.collect(b, 2, [range(size*size)]*4)
        (key, cost), = ac.crosses(b.X, 2, k).items()
        assert cost == 0
        assert np.array_equal(ac.decode_slots(key, 2), np.full((4,1), size-1))
        assert ac.maps(key, 2) == (((size-1, size-1),),)*4
    # A wide key with several returners. Canonical order and decoding
    # must work even when one of the slots is in a different view.
    x = np.zeros((4,3,257), dtype='i1')
    x[:,0,256] = 1
    x[:,1,0] = 1
    (key, cost), = ac.crosses(x, 2, 2).items()
    assert cost == 0 and ac.maps(key, 2) == (((0,256),(1,0)),)*4
    T = np.zeros((4,2,2), bool)
    T[0,0,0] = T[1,1,0] = T[2,0,1] = T[3,1,1] = True
    b = ac.Paid(T)
    k, _ = ac.collect(b, 2, [range(4)]*4)
    assert k == 1 and ac.crosses(b.X, 2, k) == {}
    assert ac.crosses(b.X, 2, 0) == {} and ac.crosses(b.X, 2, 2) == {}
    for places in product(range(2), repeat=4):
        truth = np.zeros_like(T)
        for i, j in product(range(2), repeat=2):
            truth[2*i+j, places[i], places[2+j]] = 1
        assert np.count_nonzero((b.X >= 0) & (truth != b.X)) > 1


def synthetic():
    for q in range(2, 12):
        sides = [np.tile([0,1,2],(q,1)), np.tile([2,1,0],(q,1))]
        good, bad = [(0,0)], [(1,0)]
        assert majority([good]*q+[bad]*(q-1), sides) == ((0,2),)
        assert majority([good]*(q-1)+[bad]*(q-1)+[[]], sides) is None
        for v in range(2*q):
            original = np.zeros((2*q,1), dtype=int)
            alt = original.copy()
            alt[v,0] = 1
            keep, masks = supports([original,alt], sides)
            assert keep['both'] == {0} and keep['unknown'] == {0,1}
            assert keep['left' if v<q else 'right'] == {0}
            assert keep['right' if v<q else 'left'] == {0,1}
            assert [j for j,m in enumerate(masks) if m == {0,1}] == ([v] if q>2 else [2*(v//2),2*(v//2)+1])
            corrupted = [s.copy() for s in sides]
            corrupted[v//q][v%q, :2] = sides[v//q][v%q, :2][::-1]
            wrong, _ = supports([original,alt], corrupted)
            assert wrong['both'] == {1} and wrong['unknown'] == {0,1}
    trials = 0
    for n in range(10):
        for flags in product([0,1], repeat=n):
            for b in range(n+1):
                ok, end = cap_check(flags, b)
                assert ok == (sum(flags) <= b)
                assert 0 <= end <= n
                for j in range(end):
                    assert sum(flags[:j]) <= b < sum(flags[:j])+n-j
                trials += 1
    print('PASS reconstruction, grouping and', trials, 'custodian tests')


def rows(name):
    with (HERE/name).open(encoding='ascii', newline='') as f:
        return list(csv.DictReader(f))


def aggregate():
    cost = {r['arm']: r for r in rows('group_costs.csv')}
    def numeric(r):
        return Counter({k: int(r[k]) for k in ('correct','open','false','inconsistent')})
    results = {(r['arm'],r['grouping']): numeric(r) for r in rows('group_results.csv')}
    for arm,r in cost.items():
        n = int(r['cases'])
        views = 16 if arm in ('ordinary','targeted') else 18
        assert int(r['inspections']) <= int(r['initial']) <= int(r['board'])
        assert int(r['cross']) <= int(r['initial'])
        for rule in ['none','left','right','both','unknown','known_omission']:
            assert results[arm,rule].total() == n*(views if rule=='known_omission' else 1)
        if arm.startswith('m'):
            continue
        assert results[arm,'both']['correct'] == int(r['cross_exact']) == int(r['passed']) == n
        opened = results[arm,'none']['open']
        assert results[arm,'none'] == results[arm,'unknown']
        assert opened == results[arm,'left']['open'] + results[arm,'right']['open']
        assert opened == results[arm,'known_omission']['open']
    for r in rows('gait.csv')+rows('ecg_audits.csv'):
        if r['target'] not in ('panel','bounded_panel','challenge_panel'):
            continue
        arm = r.get('design') or ('bounded' if r['target']=='bounded_panel' else 'constructed')
        assert int(r['initial']) == int(cost[arm]['initial'])
        assert int(r['disputed']) == results[arm,'none']['open']
    boundary = {int(r['redirected']): r for r in rows('ecg_boundary.csv')}
    for j in range(5,10):
        arm = 'm'+str(j)
        assert int(boundary[j]['paid_errors']) == int(cost[arm]['errors'])
        assert results[arm,'both']['correct'] == int(cost[arm]['passed'])
        for tag, field in [('right','correct'), ('open','open'), ('false','false')]:
            assert int(boundary[j]['panel_'+tag]) == results[arm,'none'][field]
    buckets = [Counter(), Counter()]
    paid = 0
    for r in rows('ecg_paid.csv'):
        paid += int(r['errors'])*int(r['cases'])
        buckets[int(r['errors'])>8].update({k:int(x) for k,x in r.items() if k!='errors'})
    assert paid == int(boundary[5]['paid_errors'])
    assert buckets[0]['cases'] == int(cost['m5']['passed'])
    assert sum(b['cases'] for b in buckets) == int(boundary[5]['n'])
    for name in ['panel','pooled']:
        for b in buckets:
            assert sum(b[name+'_'+x] for x in ('correct','open','false')) == b['cases']
        for k in ('correct','open','false'):
            assert sum(b[name+'_'+k] for b in buckets) == int(boundary[5][name+'_'+('right' if k=='correct' else k)])
    assert results['bounded','altered_both'] == Counter(correct=27, false=297, inconsistent=156)
    assert results['bounded','altered_unknown'] == Counter(correct=183, open=297)
    print('PASS aggregate reconciliation and five-redirection strata', [dict(b) for b in buckets])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    reconstruction_tests()
    synthetic()
    aggregate()

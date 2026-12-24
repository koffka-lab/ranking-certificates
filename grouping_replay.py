"""Recalculate aggregate controls from authorized, offline, frozen inputs.

Usage: python -I -B grouping_replay.py ECG_SCORES LARGE NEW_DIRECTORY
LARGE contains input/ and proof/ from the controlled gait package.
Only aggregate CSVs are written. No downloading or training.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import acquisition as ac
from audit_ecg import orders
from grouping import cap_check, cross_indices, majority, supports


def decision(indices, outputs, ref):
    if not indices:
        return "inconsistent"
    labels = {outputs[i] for i in indices}
    if len(labels) > 1:
        return "open"
    return "correct" if ref in labels else "false"


def check(arm, truth, paid, groups, candidates, labels, reference, altered=None):
    q = len(groups[0])
    asked = paid >= 0
    errors = (paid[asked] != truth[asked])
    passed, inspected = cap_check(errors, q-1)
    assert passed == (errors.sum() < q)
    f = counts[arm]
    f.update(cases=1, initial=int(asked.sum()), errors=int(errors.sum()),
             inspections=inspected, passed=int(passed), board=paid.size)
    ix = cross_indices(q)
    f['cross'] += int(asked[ix].sum())
    links = majority([list(zip(*np.where(paid[e] == 1))) for e in ix], groups)
    if arm in bounded:
        # Evaluate the returned matching in local labels on every panel.
        assert links is not None and passed
        z = np.zeros(truth.shape[1:], bool)
        for x, y in links:
            z[x, y] = True
        a = np.repeat(groups[0], q, axis=0)
        b = np.tile(groups[1], (q, 1))
        assert np.array_equal(z[a[:, :, None], b[:, None, :]], truth)
        f['cross_exact'] += 1
    keep, deleted = supports(candidates, groups)
    if arm in bounded:
        assert len(keep['both']) == 1 and keep['unknown'] == keep['none']
        for name in ['left', 'right', 'both', 'unknown']:
            assert decision(keep[name], labels, reference) in ('correct', 'open')
    def add(name, status):
        outcomes[arm, name][status] += 1
    for name, indices in keep.items():
        add(name, decision(indices, labels, reference))
    for ids in deleted:
        add('known_omission', decision(ids, labels, reference))
    if altered is not None:
        other, _ = supports(candidates, altered)
        for name in ('both', 'unknown'):
            add('altered_'+name, decision(other[name], labels, reference))
    if arm == 'm5':
        return 'over' if not passed else 'within'


def gait(folder):
    g = np.random.default_rng(23436)
    paired = np.array_split(g.permutation(1447), 16)
    single = np.array_split(g.permutation(302), 16)
    for r, (people, extra) in enumerate(zip(paired, single)):
        groups = []
        independent = np.random.default_rng(660261+r)
        for part in np.array_split(extra, 2):
            size = len(people)+len(part)
            shuffle = np.stack([g.permutation(size) for _ in range(8)])
            groups.append(independent.permutation(size)[shuffle])
        tag = 'gait%02d' % r
        with np.load(folder/'input'/(tag+'_key.npz'), allow_pickle=False) as src:
            truth = src['truth']
        with np.load(folder/'proof'/(tag+'.npz'), allow_pickle=False) as src:
            masks = src['mask']
        jobs = json.loads((folder/'input'/(tag+'_plans.json')).read_bytes())['jobs']
        records = json.loads((folder/'proof'/(tag+'.json')).read_bytes())
        for idx, (job, record, packed) in enumerate(zip(jobs, records, masks, strict=True)):
            observed = np.unpackbits(packed).reshape(truth.shape).astype(bool)
            reply = truth.copy()
            for e, i, j, value in job['force']:
                reply[e, i, j] = value
            paid = np.where(observed, reply, -1)
            candidates = [ac.decode_slots(bytes.fromhex(k), 8) for k in record['W']]
            labels = record['panel']['g']
            assert len(candidates) == len(labels)
            # Identify the reference member for evaluation only.
            a = np.arange(64).reshape(8, 8, 1)
            ref, = [v for x, v in zip(candidates, labels)
                    if int(truth[a, x[:8,None,:], x[None,8:,:]].sum()) == int(truth.sum())]
            arm = 'ordinary' if idx < 32 else 'targeted'
            check(arm, truth, paid, groups, candidates, labels, ref)


def ecg(folder):
    for r in range(15):
        with np.load(folder/('roster%02d.npz' % r), allow_pickle=False) as src:
            truth, left, ranks = src['truth'], src['left'], src['rank']
        rng = np.random.default_rng(870432+r)
        ids = np.stack([rng.permutation(12) for _ in range(18)]).reshape(2,9,12)
        assert np.array_equal(ids[0,0], left)
        independent = np.random.default_rng(9755311+r)
        groups = np.stack([independent.permutation(12)[x] for x in ids])
        top = ranks.argmin(-1)
        ref = orders(truth, top)
        p = ranks[:,0].sum(1)+ranks[:,1].sum(1).transpose(0,2,1)
        base = [np.argsort(x.ravel(), kind='stable').tolist() for x in p]
        rng = np.random.default_rng(281609+r)
        for person in range(8):
            row = int(np.flatnonzero(left == person)[0])
            spare = rng.permutation(np.flatnonzero(left >= 8))
            columns = rng.permutation(9)
            altered = groups.copy()
            altered[0,0,[row,spare[0]]] = groups[0,0,[spare[0],row]]
            for m in range(11):
                if m == 0 and person:
                    continue
                reply, priority = truth.copy(), base.copy()
                for j, e in enumerate(columns):
                    b = int(truth[e,row].argmax())
                    if m == 10:
                        a = int(spare[j]) if j < 4 else row
                        reply[e,a,b] = True
                        priority[e] = [12*a+b]+base[e]
                    elif j < m:
                        reply[e,row,b] = False
                        reply[e,spare[0],b] = True
                reader = ac.Paid(reply)
                k, _ = ac.collect(reader, 9, priority)
                possible = ac.crosses(reader.X, 9, k)
                candidates, outputs = [], []
                for key in possible:
                    candidates.append(ac.decode_slots(key, 9))
                    board = np.zeros_like(truth)
                    for e, pairs in enumerate(ac.maps(key, 9)):
                        for i, j in pairs:
                            board[e,i,j] = True
                    outputs.append(orders(board, top)[:2])
                arm = 'bounded' if m <= 4 else 'constructed' if m == 10 else 'm'+str(m)
                level = check(arm, truth, reader.X, groups, candidates,
                              [x[0] for x in outputs], ref[0], altered if 1 <= m <= 9 else None)
                if m == 5:
                    err = int(np.count_nonzero((reader.X >= 0) & (reader.X != truth)))
                    strata[err]['cases'] += 1
                    for j, target in enumerate(('panel', 'pooled')):
                        outcome = decision(range(len(outputs)), [x[j] for x in outputs], ref[j])
                        strata[err][target+'_'+outcome] += 1


def write(path, columns, rows):
    with path.open('x', newline='', encoding='ascii') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(columns.split())
        out.writerows(rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable checks')
    scores, large, dest = [Path(x).resolve() for x in sys.argv[1:]]
    if dest.exists() or dest.is_relative_to(HERE):
        raise ValueError('Use a new output folder outside the source tree')
    counts, outcomes, strata = (defaultdict(Counter) for _ in range(3))
    bounded = ('ordinary', 'targeted', 'bounded', 'constructed')
    gait(large)
    ecg(scores)
    dest.mkdir(parents=True)
    fields = 'cases initial cross cross_exact errors inspections passed board'
    write(dest/'group_costs.csv', 'arm '+fields, [
        [a]+[f[k] if k != 'cross_exact' or a in bounded else '' for k in fields.split()]
        for a, f in counts.items()])
    fields = 'correct open false inconsistent'
    write(dest/'group_results.csv', 'arm grouping '+fields, [
        [a, g]+[f[k] for k in fields.split()] for (a, g), f in outcomes.items()])
    fields = 'cases panel_correct panel_open panel_false pooled_correct pooled_open pooled_false'
    write(dest/'ecg_paid.csv', 'errors '+fields, [
        [k]+[strata[k][field] for field in fields.split()] for k in sorted(strata)])
    print('Aggregate replay complete')

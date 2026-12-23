"""Offline GPU scoring of unused adult examinations. No network or training."""
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'experiments/methods/replica'))
import cohorts
Q = 9
SEED = 870431


def enrollment():
    info = json.loads((Path(os.environ['ANCHOR_SOURCE'])/'code.json').read_bytes())
    assert int(info['id']) == 4916206
    pairfile = next(b for b in info['files'] if b['key']=='exams_part16.zip')
    assert pairfile['checksum']=='md5:64c210e19cf1c0abac3e643f88708ebd'
    groups = collections.defaultdict(list)
    required = set()
    with cohorts.check('exams.csv').open() as f:
        for row in csv.DictReader(f):
            e = int(row['exam_id'])
            shard = int(row['trace_file'].split('part')[1].split('.')[0])
            if shard == 16:
                required.add(e)
            groups[row['patient_id']].append((shard,int(row['age']),e,row['is_male']))
    pairs, singles = [], []
    for records in groups.values():
        if any(shard!=16 or age<18 for shard,age,_,_ in records):
            continue
        if len(records)==1:
            singles.append(records[0][2])
        elif len(records)==2:
            a,b = sorted(records)
            if a[3]==b[3] and 1<=b[1]-a[1]<=6:
                pairs.append((a[2],b[2]))
    rng = np.random.default_rng(SEED)
    pairs = sorted(pairs)
    singles = rng.permutation(sorted(singles))[:512].tolist()
    needed = set(singles) | {e for pair in pairs for e in pair}
    assert len(pairs)==124 and len(needed)==len(pairs)*2+len(singles)
    data = cohorts.read_shard(16,required,needed)
    assert set(data)==needed
    # Central 2700 samples of each 4096-sample exam, never fitted to outcomes.
    data = {e:x[50:-50].reshape(Q,300,12) for e,x in data.items()}
    codes = {e:hashlib.sha256(x.tobytes()).digest() for e,x in data.items()}
    freq = collections.Counter(codes.values())
    def valid(e):
        x = data[e]
        return freq[codes[e]]==1 and np.isfinite(x).all() and (np.ptp(x,axis=1)>0).any(1).all()
    pairs = [p for p in pairs if all(map(valid,p))]
    singles = [s for s in singles if valid(s)]
    rng.shuffle(pairs)
    n = len(pairs)//8
    assert n>0 and len(singles)>=8*n
    print('eligible pairs',len(pairs),'rosters',n,flush=True)
    for r in range(n):
        x = pairs[8*r:8*r+8]
        exams = [[p[j] for p in x]+singles[8*r+4*j:8*r+4*j+4] for j in range(2)]
        yield np.stack([[data[e] for e in side] for side in exams]),len(pairs)


def features(x):
    x = x.astype('f8').transpose(0,1,2,4,3)
    x -= x.mean(-1,keepdims=True)
    u = np.fft.rfft(x,n=600)
    v = np.fft.irfft(abs(u)**2)[...,1:101]
    v /= np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-16)
    v = v.reshape(2,12,Q,-1)
    return v/np.linalg.norm(v,axis=-1,keepdims=True)


def score_rosters(destination):
    destination = Path(destination).resolve()
    if destination.is_relative_to(HERE) or destination.exists():
        raise ValueError('Supply a new private working directory outside the repository')
    destination.mkdir(parents=True)
    sys.path.insert(0,str(HERE/'experiments/large'))
    start = Path.cwd()
    import score
    os.chdir(start)
    gpu = score.gpu
    try:
        for r,(x,num) in enumerate(enrollment()):
            rng = np.random.default_rng(SEED+1+r)
            ids = np.stack([rng.permutation(12) for _ in range(2*Q)]).reshape(2,Q,12)
            v = features(x)
            ranks, truth = [], []
            for i in range(Q):
                for j in range(Q):
                    a,b = ids[0,i],ids[1,j]
                    truth.append((a[:,None]==b[None,:]) & (a[:,None]<8))
                    z = np.vstack((v[0,a,i],v[1,b,j]))
                    raw = gpu.mul(z,z.T)
                    cpu = z@z.T
                    assert np.max(abs(raw-cpu))<1e-11
                    def transform(G):
                        return np.array(list(score.matrices(G.round(10),12)),dtype='f4')
                    X = transform(raw)
                    Y = transform(cpu)
                    rank = gpu.ranks(X.reshape(-1,12)).reshape(X.shape)
                    assert np.array_equal(rank,1+np.argsort(np.argsort(-Y,kind='stable'),kind='stable'))
                    ranks.append(rank.astype('u1'))
            np.savez_compressed(destination/('roster%02d.npz'%r),rank=ranks,truth=truth,
                                left=ids[0,0],eligible=num)
            print('checked',r+1,flush=True)
        print('PASS GPU and CPU ranks',gpu.name,gpu.launched,flush=True)
    finally:
        gpu.close()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    score_rosters(sys.argv[1])

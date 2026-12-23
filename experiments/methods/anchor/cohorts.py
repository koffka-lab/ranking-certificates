"""Verified local data input. No deserialization of Python objects or import of any external study code."""

def _directory(variable):
    # Configure input roots outside the checkout. No implicit directory lookup.
    import os
    from pathlib import Path
    value = os.environ.get(variable)
    if not value or not Path(value).is_absolute():
        raise RuntimeError(f"Set {variable} to an absolute directory")
    directory = Path(value).resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(variable)
    return directory

import csv,hashlib,json,collections,io,struct,os,zipfile,shutil,gc
import numpy as np
from pathlib import Path

def hashfile(p,alg='sha256'):
    with p.open('rb')as f:return hashlib.file_digest(f,alg).hexdigest()
def check(name):
    info=json.loads((_directory('ANCHOR_SOURCE')/'code.json').read_bytes())
    file=next(x for x in info['files']if x['key']==name)
    p=_directory('ANCHOR_SOURCE')/name
    assert p.stat().st_size==file['size'] and 'md5:'+hashfile(p,'md5')==file['checksum'],name
    return p
def ecg_indices():
    patients=collections.defaultdict(list);parts=[{}for _ in range(3)]
    with check('exams.csv').open()as file:
        for row in csv.DictReader(file):
            i=int(row['trace_file'].split('part')[1].split('.')[0]);e=int(row['exam_id'])
            if i<3:
                assert e not in parts[i];parts[i][e]=1
            patients[row['patient_id']].append((int(row['age']),e,i,row['is_male']))
    strata={'C2':[],'C36':[]};singles=[];excluded=collections.Counter()
    for pid,v in patients.items():
        ages=[a[0]for a in v]
        if len(set(a[3]for a in v))>1 or min(ages)<18 or max(ages)-min(ages)>6:continue
        hits=sorted(x for x in v if x[2]<3)
        if not hits:continue
        if len(v)==1:singles.append((pid,hits[0][1]));continue
        gap=hits[-1][0]-hits[0][0]
        if gap<2:continue
        last=min(x for x in hits if x[0]==hits[-1][0])
        strata['C2' if gap==2 else 'C36'].append((pid,hits[0][1],last[1],gap))
    pairs=set(p for g in strata.values()for p,*_ in g)
    assert len(pairs)==sum(map(len,strata.values()))and pairs.isdisjoint(p for p,_ in singles)
    # extra singletons provide a reserve for unusable signals
    reserve=np.random.default_rng(82600).permutation(sorted(x[1]for x in singles))[:256].tolist()
    return parts,strata,reserve
def read_shard(i,expected,need):
    # These releases use contiguous, unfiltered little endian numeric datasets.
    # Refuse any other layout. Locations, lengths and type messages are checked per shard.
    p=check('exams_part%d.zip'%i);results={}
    with zipfile.ZipFile(p)as z:
        info=z.getinfo('exams_part%d.hdf5'%i)
        with z.open(info)as f:
            head=f.read(2048)
            assert head[:8]==b'\x89HDF\r\n\x1a\n' and head[720:736]==b'exam_id\x00tracings'
            assert head[848:860].startswith(b'\x03\x00') and head[1488:1496].hex()=='11201f0004000000'
            n=struct.unpack_from('<Q',head,832)[0]
            assert struct.unpack_from('<QQQ',head,1432)==(n,4096,12)
            assert head[896:898]==head[1536:1538]==b'\x03\x01'
            assert struct.unpack_from('<QQ',head,898)==(2048,8*n)
            offset,size=struct.unpack_from('<QQ',head,1538)
            assert offset==2048+8*n and size==n*4096*12*4 and info.file_size==size+offset
            index=np.frombuffer(f.read(8*n),'<i8')
            assert n==len(expected)+1 and set(index)==set(expected)|{0}
            for q in range(0,n,64):
                count=min(64,n-q)
                data=np.frombuffer(f.read(count*4096*12*4),'<f4').reshape(count,4096,12)
                for key,x in zip(index[q:q+count],data):
                    if int(key)in need:results[int(key)]=x[648:3448].copy()
            assert f.read(1)==b''
    return results
def ecg():
    parts,groups,reserve=ecg_indices()
    need={v for g in groups.values()for _,a,b,_ in g for v in [a,b]}|set(reserve)
    traces={}
    for i,expected in enumerate(parts):
        d=read_shard(i,expected,need)
        assert not d.keys()&traces.keys();traces.update(d)
    assert set(traces)==need
    keys={e:hashlib.sha256(x).digest()for e,x in traces.items()};counts=collections.Counter(keys.values())
    def valid(e):
        x=traces[e]
        return counts[keys[e]]==1 and np.isfinite(x).all() and all(np.any(y.std(0)>0)for y in x.reshape(4,700,12))
    single=iter([e for e in reserve if valid(e)])
    for tag,roster in groups.items():
        names=sorted([(p,a,b,g)for p,a,b,g in roster if valid(a) and valid(b)])
        L=[a for _,a,b,g in names]+[next(single)for _ in range(16)]
        R=[b for _,a,b,g in names]+[next(single)for _ in range(16)]
        assert len(set(L+R))==2*len(L)
        raw=np.stack([np.stack([traces[a]for a in side])for side in (L,R)])
        details=dict(eligible=len(roster),excluded=len(roster)-len(names),gaps=dict(collections.Counter(g for *_,g in names)),singletons_per_side=16)
        yield tag,raw.reshape(2,len(L),4,700,12).transpose(0,2,1,3,4).reshape(8,len(L),700,12),details

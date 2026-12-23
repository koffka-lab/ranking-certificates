"""Record-disjoint enrollment. No names, waveform data or source IDs in public-facing results."""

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

from pathlib import Path
import os,sys,csv,json,collections,hashlib,time
import numpy as np
sys.path.insert(0,os.getcwd());import cohorts
def roster():
    parts,old,old_single=cohorts.ecg_indices()
    previous={p for vals in old.values()for p,_,_,_ in vals}
    old_need=set(old_single)|{z for vals in old.values()for _,a,b,_ in vals for z in (a,b)}
    assert len(previous)==1660 and len(old_need)==3576
    parts.append({});d=collections.defaultdict(list)
    with cohorts.check('exams.csv').open()as f:
        for a in csv.DictReader(f):
            i=int(a['trace_file'].split('part')[1].split('.')[0]);e=int(a['exam_id'])
            if i==17:parts[-1][e]=1
            d[a['patient_id']].append((int(a['age']),e,i,a['is_male']))
    singles=[];pairs={'A':[],'B':[]}
    for p,vals in sorted(d.items()):
        if p in previous:continue
        ages=[v[0]for v in vals]
        if len({v[3]for v in vals})>1 or max(ages)-min(ages)>6 or min(ages)<18:continue
        rem=sorted(v for v in vals if v[2]in (0,1,2,17))
        if not rem:continue
        if len(vals)==1:
            if rem[0][1]not in old_need:singles.append(rem[0][1])
            continue
        gap=rem[-1][0]-rem[0][0]
        if gap==0:continue
        last=min(v for v in rem if v[0]==rem[-1][0])
        if gap>=2:assert 17 in (last[2],rem[0][2])
        pairs['A'if gap==1 else 'B'].append((rem[0][1],last[1],gap))
    assert len(d)==233770 and len(singles)>5300
    reserve=np.random.default_rng(934200).permutation(sorted(singles))[:5200].tolist()
    need={j for vals in pairs.values()for a,b,_ in vals for j in (a,b)}|set(reserve)
    assert len(need)==sum(map(len,pairs.values()))*2+5200 and old_need.isdisjoint(need)
    print('Candidates',list(map(len,pairs.values())),'singles',len(reserve),flush=True)
    traces={}
    for i,part in zip((0,1,2,17),parts):
        if i==17:
            last=_directory('NEW_SHARD')/'exams_part17.zip'
            for _ in range(1200):
                if last.exists():
                    with last.open('rb')as f:
                        if f.seek(0,2)==782633664:break
                time.sleep(2)
        got=cohorts.read_shard(i,part,need|old_need)
        assert not got.keys()&traces.keys()
        traces.update(got)
        print('Verified',i,'selected records',len(got),flush=True)
    assert set(traces)==need|old_need
    keys={e:hashlib.sha256(x).digest()for e,x in traces.items()}
    multiplicity=collections.Counter(keys.values())
    def reason(e):
        x=traces[e]
        if multiplicity[keys[e]]>1:return 'duplicate'
        if not np.isfinite(x).all():return 'nonfinite'
        if not (np.ptp(x.reshape(8,350,12),axis=1)>0).any(1).all():return 'flat'
        return ''
    bank=iter(e for e in reserve if not reason(e))
    used=set();groups=[];enrollment={}
    for lab,people in pairs.items():
        eligible=[];screen=collections.Counter()
        for a,b,g in people:
            v=reason(a)or reason(b)
            if v:screen[v]+=1
            else:eligible.append((a,b,g))
        order=np.random.default_rng(934201+int(lab=='B')).permutation(len(eligible))
        sets=np.array_split(order,len(eligible)//16)
        sizes=[];gaps=collections.Counter()
        for i,ss in enumerate(sets):
            L,R,age=zip(*(eligible[v]for v in ss))
            gaps.update(age);k=len(L);headers=[]
            for side in [L,R]:
                samples=list(side)+[next(bank)for _ in range(16)]
                assert used.isdisjoint(samples)
                used.update(samples)
                headers.append(np.stack([traces[e]for e in samples]))
            sizes.append(k)
            groups.append((lab+str(i+1).zfill(3),np.stack(headers)))
        enrollment[lab]=dict(screened=len(people),excluded=dict(screen),eligible=len(eligible),age_diff=dict(gaps),rosters=len(sets),min_k=min(sizes),max_k=max(sizes))
    assert len(used)==len({keys[j]for j in used}) and {keys[j]for j in used}.isdisjoint(keys[i] for i in old_need)
    enrollment.update(exams=len(used),old_exam_overlap=0,old_candidates=len(old_need),old_signal_overlap=0,distractors=32*len(groups))
    print(enrollment,flush=True)
    return groups,enrollment


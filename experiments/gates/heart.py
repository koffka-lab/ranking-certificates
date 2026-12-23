"""Verify ages for the ECG candidates and reserves used by the two enrollment programs."""
from pathlib import Path
import sys,os,hashlib,csv,json,subprocess,collections
import numpy as np
root=Path(__file__).resolve().parents[1];home=root.parent
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def age():
    os.chdir(root/'methods/replica')
    sys.path.insert(0,os.getcwd())
    import cohorts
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
    sets=old_need,need
    ages={}
    with cohorts.check("exams.csv").open()as f:
        for r in csv.DictReader(f):
            e=int(r['exam_id']);assert e not in ages
            if e in sets[0]or e in sets[1]:
                assert r['age'].isdecimal()
                ages[e]=int(r['age'])
    data={}
    for key,group in zip(['anchor','replication'],sets):
        a=[ages[i]for i in group]
        data[key]=dict(candidates_including_reserves=len(a),missing=0,min_age=min(a),max_age=max(a),below18=sum(x<18 for x in a))
        assert min(a)>=18 and max(a)<=120
    print(data,flush=True);(root/'gates/ECG.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':age()

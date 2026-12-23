"""Local verification from shuffled inputs. Never opens raw measurements."""
from pathlib import Path
import numpy as np, hashlib,os,sys,json,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import outcomes
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(f):return json.loads(Path(f).read_bytes())
def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    os.chdir(Path(__file__).resolve().parent)
    assert js('large/Age.json')==js('small/Age.json')==js('radius/Age.json')
    for file in ['large/Age.json','gates/ECG.json','gates/Eyes.json']:
        for k,v in js(file).items():
            assert v['below18']==0 and (v.get('unknown',v.get('missing',v.get('missing_age')))==0)
    assert js('gates/RoleAudit.json')['same_returners']==281
    print('PASS age and roster summaries, including reserves')
    for folder,pattern in [('small','Seal.json'),('large','proof/*.seal'),('radius','calc/*.seal')]:
        seals=list(Path(folder).glob(pattern))
        assert len(seals)=={'small':1,'large':16,'radius':6}[folder]
        for f in seals:
            for path,h in js(f).items():assert sha(Path(folder)/path)==h
    print('PASS 23 sealed output or input groups')
    for q in ['anchor','replica']:
        m=js(q+'/Regenerated.json')
        assert len(m)==(4 if q=='anchor'else 263)
        for k,h in m.items():assert sha(Path(q)/'input'/k)==h
    assert outcomes.summarize()==js('Outcomes.json') or json.loads(json.dumps(outcomes.summarize()))==js('Outcomes.json')
    small=outcomes.rows('small/Trials.csv')
    assert len(small)==784 and all(v['A']<=v['B'] and v['adaptive']<=v['A']and v['prefix']<=v['B']for v in small)
    t=outcomes.rows('large/Trials.csv')
    assert len(t)==1774 and len({(v['tag'],v['case'])for v in t})==887 and all(v['A']<=v['B']and v['adaptive']<=v['A']and v['prefix']<=v['B']for v in t)
    assert all(not v.get('regular_errors')for v in js('small/Review.json').values())
    print('PASS 784 small runs, 887 larger boards, both policy bounds and conditional resampling')
    total=sum(js('small/input/'+n+'.json')['lists']for n in ['walk','eye'])+js('Outcomes.json')['gait']['lists']
    total+=sum(js('radius/input/'+t+'.json')['lists'] for t in ['gait','stable'])
    total+=sum(js('anchor/input/'+t+'.json')['lists']for t in ['C2','C36'])
    total+=js('replica/Findings.json')['gpu']['lists']
    assert total==9653104
    assert js('anchor/Previous.json')['checks']==4527680 and js('anchor/StableReplay.json')['checks']==1258752
    for name,vals in [('gait',js('anchor/Previous.json')['rows'][0][2]),('stable',js('anchor/StableReplay.json')['rows'][0][2])]:
        assert vals==([[836,30,90,39,17,0],[1016,76,317,143,109,0]]if name=='gait'else [[896,58,182,0,0,0],[1046,205,441,0,0,0]])
    d=js('replica/Findings.json')['results']['All']
    assert [d[k]for k in ['N','wins','ties','losses','primary','exact','strongWins']]==[3144,36,3108,0,174026,173990,5]
    print('PASS',total,'GPU ranking or top-choice outputs accounted for, 267 ECG inputs match, allocation minima and ECG comparisons confirmed')
if __name__=='__main__':main()


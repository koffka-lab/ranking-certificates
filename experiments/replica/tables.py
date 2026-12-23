"""Roster-level estimates. The two age strata retain their original sample sizes."""
from pathlib import Path
from collections import Counter
import csv,json,numpy as np,itertools
def write(name,rows):
    with open(name+'.csv','w',newline='')as f:csv.writer(f).writerows(rows)
def tex(name,rows):
    Path(name+'.tex').write_text('\n'.join(' & '.join(map(str,r))+r' \\' for r in rows)+'\\hline\n')
def read(p):return json.loads(p.read_bytes())
keys='roster k q spares galleryTie b outcome exact families multiplicity primary reverse stronger unresolvedIndicatorPlusExact personsWithGap'.split()
allrows=[];stats=Counter();audit=Counter();changes=Counter();peak=0
for p in sorted(Path('calc').glob('*.json')):
    d=read(p);allrows+=d['rows']
    a=read(Path('input')/p.name)
    for v in a['designs'].values():
        for key in ['lists','rounded','top_ties']:stats[key]+=v[key]
        peak=max(peak,v['maxdiff'])
    for key,info in d['gaps'].items():
        if key.split('_')[2]=='0':
            audit['essential']+=len(info['drop_witnesses'])
            for _,_,b in info['drop_witnesses']:audit['witness_'+str(b)]+=1
    with np.load(p.with_suffix('.npz'))as z:
        for q,s in itertools.product([4,8],[4,16]):
            h=f'{q}_{s}_'
            if h+'1hits'in z:
                changes['designs']+=1
                for k in ['hits','threat','cost'+str(q),'cost'+str(2*q-1)]:
                    changes['changed_'+k]+=int(np.count_nonzero(z[h+'0'+k]!=z[h+'1'+k]))
write('Paired',[keys]+allrows)
lookup={(r[0],*r[2:7]):r for r in allrows}
base=[r for r in allrows if not r[4]]
main=[r for r in base if r[5]!=r[2]]
alt=[lookup.get((r[0],r[2],r[3],1,r[5],r[6]),r)for r in main]
control=[r for r in base if r[5]==r[2]]
assert len(main)==len(control)==3144
groups=['A','B']
outcomes=['Panel order','Panel reversal','Panel leaders','Pooled order','Pooled reversal','Pooled leaders']
def summary(rows):
    C=np.array([r[7:14]for r in rows],dtype=np.int64)
    g=C[:,1:]-C[:,0:1];v=g[:,2]
    assert g.min()>=0 and g[:,-1].max()==0
    return dict(N=len(rows),rosters=len({r[0]for r in rows}),winningRosters=len({r[0]for r in rows if r[10]>r[7]}),
        exact=int(C[:,0].sum()),primary=int(C[:,3].sum()),saved=int(v.sum()),wins=int((v>0).sum()),ties=int((v==0).sum()),losses=int((v<0).sum()),maxGap=int(v.max()),
        familyWins=int((g[:,0]>0).sum()),weightedWins=int((g[:,1]>0).sum()),reverseWins=int((g[:,3]>0).sum()),strongWins=int((g[:,4]>0).sum()),
        strongSavings=int(g[:,4].sum()),nonzero=int((C[:,3]>0).sum()))
analysis={'All':summary(main),'Control':summary(control),'Alternate':summary(alt)}
for c in groups:analysis[c]=summary([r for r in main if r[0][0]==c])
for q,s in itertools.product([4,8],[4,16]):analysis[f'{q}/{s}']=summary([r for r in main if r[2:4]==[q,s]])
for j,h in enumerate(outcomes):analysis[h]=summary([r for r in main if r[6]==j])
for c,q,s,j in itertools.product(groups,[4,8],[4,16],range(6)):
    a=[r for r in main if r[0][0]==c and r[2:4]==[q,s] and r[6]==j]
    analysis[f'{c}/{q}/{s}/{j}']=summary(a)
write('Breakdown',[['group',*analysis['All']]]+[[k,*v.values()]for k,v in analysis.items()])
write('Savings',[keys]+[r for r in main if r[10]>r[7]])
def row(k):
    d=analysis[k];return [k]+[format(d[v],',')for v in ['N','exact','primary','wins','reverseWins','strongWins']]
tex('gapcost',[row(k)for k in ['A','B','All','4/4','4/16','8/4','8/16']])
tex('gapout',[[k,*row(k)[2:]]for k in outcomes])
gen=np.random.default_rng(932177);samples={};boots={}
for group in groups:
    Y=[]
    for t in sorted({r[0]for r in main if r[0][0]==group}):
        y=summary([r for r in main if r[0]==t])
        assert y['N']==24
        Y.append([y[x]for x in ['wins','N','saved','primary','strongSavings','strongWins']])
    samples[group]=np.array(Y)[gen.integers(len(Y),size=(20000,len(Y)))].sum(1)
samples['All']=samples['A']+samples['B']
for k,Y in samples.items():
    v,n,h,m,s,w=Y.T
    boots[k]=np.quantile(100*np.array([v/n,h/m,s/(m-h+s),w/n]),[.025,.975],axis=1).T.tolist()
details=dict(results={k:v for k,v in list(analysis.items())[:5]},sensitivity=changes,gpu=stats,peak=peak,proof=audit,bootPercent=boots,
    order=['primary_win_rate','primary_fraction_links','strong_fraction_links','strong_win_rate'])
print(json.dumps(details))
Path('Findings.json').write_text(json.dumps(details,indent=2))

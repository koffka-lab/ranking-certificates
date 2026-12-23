"""Aggregate finite tests only. Substitutions are not independent participant trials."""
import numpy as np,json,csv,sys,os
from pathlib import Path
sys.path.insert(0,os.getcwd())
from measure import tags
def read(p):return json.loads(Path(p).read_bytes())
def write(p,h,r):
    with open(p,'w',newline='')as f:
        w=csv.writer(f);w.writerow(h);w.writerows(r)
if __name__=='__main__':
    cases=[];scores=[];checks=[];counter={}
    for tag in tags+['gazeeight','vreight']:
        p='calc/'+tag
        s=read('input/'+tag+'.json')
        q=8 if tag.endswith('eight')else 4
        k=s['paired'];n=s['n']
        if q==4:
            r=read(p+'.verified');rows=r['summary'];hits=r['H'];cnt=r['witnesses']
            tie=read(p+'.tie')['summary']if s['top_ties']else None
        else:
            r=read(p+'.eight');rows=[r['summary']];hits=r['hits'];cnt=len(r['examples'])
            tie=[r['reverse'][1:]]if 'reverse'in r else None
        scores.append([tag,q,k,n,s['eligible'],s['lists'],len(s['top_ties']),r['ties'],s['max_error'],2*q*q*k,*hits])
        for j,(b,total,*v) in enumerate(rows):
            assert total==(2*q*k*(n-k) if j==0 else q*q*k*(n-k)**2)
            assert all(0<=value<=total for value in v)
            cases.append([tag,q,k,n,b,total,*v])
            if tie is not None:checks.append([tag,q,b,*tie[j]])
            agg=counter.setdefault(b,np.zeros(7,'i8'));agg+=[total,*v]
        print(tag,rows,[round(100*h/(2*q*q*k),2)for h in hits],cnt)
    h=['alternatives','panel_order','panel_reversal','panel_leaders','pooled_order','pooled_reversal','pooled_leaders']
    write('Boundary.csv',['source','q','k','gallery','radius',*h],cases)
    write('Ties.csv',['source','q','radius',*h],checks)
    write('Hits.csv',['source','q','k','gallery','eligible','lists','topTies','directionsWithTies','maxDiff','probes','cos','symZ','CSLS','dual','krec','auto','spectral'],scores)
    counts=dict(lists=sum(r[5]for r in scores),ties=sum(r[6]for r in scores),largest=max(r[8]for r in scores),byradius={int(k):v.tolist()for k,v in counter.items()})
    Path('Totals.json').write_text(json.dumps(counts,indent=2));print(counts)

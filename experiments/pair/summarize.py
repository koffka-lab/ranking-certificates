from pathlib import Path
import csv,numpy as np,collections,json
D=Path(__file__).resolve().parent
def rows(p):
 return [{k:(int(v)if v.isdecimal()else v)for k,v in a.items()}for a in csv.DictReader(p.open())]
def report(p=D):
 Z=rows(p/'Outcomes.csv')
 trials=rows(p/'Trials.csv')
 sc=json.loads((p/'GPU.json').read_bytes())['rosters']
 out=[]
 for name in ('partial','previous'):
  a=[t for t in trials if t['design']==name]
  r=[t for t in sc if t['name']==name]
  print(name,'probes',sum(t['k']*128 for t in r),'hits',np.sum([t['hits']for t in r],0),'ties',np.sum([t['ties']for t in r],0))
  for tag in ('unchanged','left','right','swap'):
   m=[t for t in a if t['tag']==tag]
   print(tag,'changed,pool,strict,directed,budget',*[sum(x[k]for x in m)for k in ['panelChanged','poolChanged','strictFlip','directions','paid']])
  m=[t for t in a if t['tag']=='unchanged']
  print('clique',collections.Counter(z['maxClique']for z in m),'all',sum(z['minClique']==(23 if name=='partial'else 5)for z in m))
  print('C/paid/worlds',sum(q['C']for q in a),sum(q['paid']for q in a),sum(q['candidates']for q in a))
  data=collections.defaultdict(list)
  for t in Z:
   if t['design']==name:data[t['policy'],t['bits']].append(t)
  for (lab,b),q in data.items():
   factor=32 if lab=='parity'else 1
   def s(m,key):return sum(x[key]for x in m)/factor
   v=[]
   for sel in [True,False]:
    m=[x for x in q if (x['tag']=='unchanged')==sel]
    z=[s(m,k)for k in ('panel','wrong','pool','poolwrong')]
    v+=z[:2]
    out.append([name,lab,b,factor,'unchanged'if sel else 'altered',len(m)//factor,*z])
   print(lab,b,*v)
 with (p/'Table.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow('design policy bits masks scenario trials decided wrong pooled poolWrong'.split());w.writerows(out)
if __name__=='__main__':report()

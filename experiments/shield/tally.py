import csv,json,collections,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
def summary(p=D):
 a=[{k:(int(v)if v.isnumeric()else v)for k,v in r.items()}for r in csv.DictReader((p/'Cases.csv').open())]
 assert len(a)==4992
 def select(**f):return [r for r in a if all(r[k]==v for k,v in f.items())]
 m=json.loads((p/'Scores.json').read_text())['boards']
 H=np.sum([r['hits']for r in m],0);num=sum(r['k']*128 for r in m)
 print('hits',H,num,'percent',H/num*100)
 print('ties',np.sum([r['ties']for r in m],0))
 b=select(law='clean',policy='old')
 print('acquisition',sum(r['C']for r in b),len(b),sum(24*r['k']+9 for r in b),sum(r['alternatives']for r in b))
 print('sensitive',sum(r['sensitive']for r in b),sum(r['active']for r in b),sum(r['sensitive']==r['active'] for r in b))
 for case in ['clean','move','rank','swap']:
  r=select(law='clean',policy='old',case=case)
  print(case,'wrong,pooled,directions,strict,sensitive,full',*[sum(x[key]for x in r)for key in ['panelWrong','poolWrong','directions','strict','sensitive']],sum(x['sensitive']==x['active']for x in r))
 for law in ['clean','erase','random','shared']:
  for pol in ['fixed','split','focus']:
   r=[x for x in select(law=law,policy=pol)if x['case']!='clean']
   print(law,pol,'wrong',sum(x['panelWrong']for x in r),'stops',*[sum(x['panelStop']<=q*x['k']for x in r)for q in [8,16,24]],sum(x['panelStop']for x in r),max(x['panelStop']for x in r),'pool',sum(x['poolStop']for x in r),'clean',sum(x['panelStop']for x in select(law=law,policy=pol,case='clean')))
 # Summarize paired differences with resampling at the roster level.
 def values(pol,condition,field='panelStop'):
  return np.array([[x[field]for x in select(policy=pol,roster=i)if condition(x)]for i in range(78)])
 rng=np.random.default_rng(104)
 boot=rng.integers(0,78,(10000,78))
 for name,c in [('attacks',lambda x:x['law']!='shared'and x['case']!='clean'),('controls',lambda x:x['law']!='shared'and x['case']=='clean')]:
  A=values('focus',c)
  for p2 in ['fixed','split']:
   B=values(p2,c)
   delta=(B-A).mean(1)
   print(name,p2,'mean paired savings',delta.mean(),np.quantile(delta[boot].mean(1),[.025,.975]),'W/T/L',np.sum(B>A),np.sum(B==A),np.sum(B<A),'totals',A.sum(),B.sum())
if __name__=='__main__':summary()

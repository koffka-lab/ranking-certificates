import csv,json,sys,collections,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
def summarize(p=D):
 r=list(csv.DictReader((p/'Decisions.csv').open()))
 metrics='paid joint wrong pooled poolWrong panelSigns signWrong poolSigns psWrong'.split()
 a=collections.defaultdict(lambda:np.zeros(1+len(metrics),dtype='i8'));d={}
 for x in r:
  t=x['kind'];s=int(x['stress']);z=int(x['copy']);m=x['policy'];c='control'if x['tag']=='unchanged'else 'altered'
  e=np.array([1]+[int(x[q])for q in metrics])
  for scope in ('all',t):a[scope,c,s,z,m]+=e
  if c=='altered' and z==32 and m in ('locate','split','original'):
   d.setdefault((s,t,m),collections.Counter())[int(x['roster'])]+=int(x['joint'])
 with (p/'Summary.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow(['group','condition','stress','copy','policy','trials',*metrics])
  for key,x in sorted(a.items()):w.writerow([*key,*x.tolist()])
 out=[];rng=np.random.default_rng(959341)
 for s in [0,1]:
  for m in ['split','original']:
   groups=[];samples=[]
   for t in ('ECG1to6','ECG7','Gaze34'):
    q=d[s,t,'locate'];b=d[s,t,m]
    diff=np.array([q[i]-b[i]for i in sorted(q)])
    draw=rng.integers(0,len(diff),size=(10000,len(diff)))
    groups.extend(diff.tolist());samples.append(diff[draw].sum(1))
   out.append(dict(stress=s,relativeTo=m,delta=sum(groups),pp=100*sum(groups)/63,ci=(100*np.quantile(np.sum(samples,0)/63,[.025,.975])).tolist()))
 (p/'Paired.json').write_text(json.dumps(out,indent=2))
 print(out)
 for s in (0,1):
  for t in ('ECG1to6','ECG7','Gaze34','all'):
   print(s,t,'half',[(m,a[t,'altered',s,32,m][2])for m in ['locate','split','original','fixed']],'totals',[sum(a[t,'altered',s,j,m][2]for j in range(65))for m in ('locate','split')])
if __name__=='__main__':summarize()

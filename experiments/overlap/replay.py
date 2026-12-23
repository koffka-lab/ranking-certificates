"""Checks without accessing the original files, plus an optional full CPU rerun and source GPU comparison."""
import numpy as np,hashlib,tempfile,sys,subprocess,json,csv,os
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 import trials,ring,whole,combined
 for f,h in json.loads((D/'Design.json').read_bytes()).items():assert sha(D/f)==h,f
 if '--source'in sys.argv:subprocess.run([sys.executable,'-I','-B',str(D/'source.py')],check=True)
 for i,g in enumerate(json.loads((D/'Measured.json').read_bytes())['rosters']):
  with np.load(D/('p%02d.npz'%i))as f:
   for v in ('v','r','t'):assert hashlib.sha256(f[v].tobytes()).hexdigest()==g[v]
   V=f['v'];T=f['t']
   for cut,j in enumerate([*range(7),*range(8,15)]):assert np.array_equal(T[:,cut,0,V[j]],T[:,cut,1,V[j+1]])
   assert np.array_equal(np.sort(f['r'],-1),np.broadcast_to(np.arange(1,V.shape[1]+1),f['r'].shape))
 print('PASS prior lock, ranks, packet and reference seals',flush=True)
 with tempfile.TemporaryDirectory(dir=D.parent)as t:
  o=Path(t)
  whole.run(o,D)
  combined.run(o,D)
  assert sha(o/'Mixed.csv')==sha(D/'Mixed.csv')
  assert sha(o/'Whole.csv')==sha(D/'Whole.csv')
  if '--full'in sys.argv:
   trials.run(o,D);ring.solve(o,D)
   for name in ['Results.csv','Records.json','Followup.csv']:assert sha(o/name)==sha(D/name),name
   print('PASS all original, alternate and exploratory traces regenerated')
  if '--check'in sys.argv:
   for file in ['checks.py','checkring.py']:subprocess.run([sys.executable,'-I','-B',str(D/file)],check=True)
 a=list(csv.DictReader((D/'Results.csv').open()))
 h=list(csv.DictReader((D/'Followup.csv').open()))
 def key(x):return x['roster'],x['rep'],x['attack']
 budget={key(x):x['paid']for x in a}
 assert len(a)==8288 and len(h)==3696 and len(budget)==448 and all(x['paid']==budget[key(x)]for x in a+h)
 for x in a+h:
  if x.get('rule')!='shared' and x['law']!='joint':
   assert int(x['wrong'])==int(x['errors'])==int(x['poolWrong'])==0
 for tag,n,wrong,partial,more in [('gait',144,139,92,109),('ecg',192,189,125,138)]:
  def filt(z):return [x for x in z if x['cohort']==tag and x['attack']!='clean']
  def count(rows,col,**K):return sum(int(x[col])for x in filt(rows)if all(x[k]==v for k,v in K.items()))
  assert count(a,'wrong',rule='shared')==wrong
  assert count(a,'full',width='2',law='single',rule='complete')==partial
  assert count(h,'full',law='single',mode='extra')==more
  for m in ['ring','double']:
   assert count(h,'full',mode=m,law='single')==n
   assert count(h,'wrong',mode=m,law='joint')==wrong
 z=list(csv.DictReader((D/'Mixed.csv').open()))
 assert len(z)==1432
 for x,y in zip(z[::2],z[1::2]):
  assert all(x[k]==y[k] for k in x if k not in ('law','badEdges'))
 for name,N,n,signs in [('local',336,336,3360),('control',112,0,770),('whole',268,0,1821)]:
  u=[b for b in z if b['change']==name and b['law']=='single']
  assert len(u)==N and sum(int(x['full'])for x in u)==n and sum(int(x['pooledSigns'])for x in u)==signs
  if name!='whole':assert all(b['paid']==budget[key(b)]for b in u)
 print('PASS 1432 decisions with hidden fault category')
 print('PASS equal trial budgets, all endpoints, and whole-track control regenerated',flush=True)
if __name__=='__main__':run()

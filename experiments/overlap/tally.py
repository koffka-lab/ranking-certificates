from pathlib import Path
import json,csv,numpy as np,collections
D=Path(__file__).resolve().parent
def run(p=D):
 R=list(csv.DictReader((p/'Results.csv').open()))
 M=json.loads((p/'Measured.json').read_bytes())
 def array(s,c):return np.array([int(r[c])for r in s])
 for tag in ['gait','ecg']:
  a=[r for r in R if r['cohort']==tag]
  b=[r for r in a if r['attack']!='clean'];rosters=[z for z in M['rosters']if z['name'].lower()==tag]
  g=[r for r in b if r['rule']=='shared']
  print(tag,len(g),'budgets',sum(array(g,'C')),sum(array(g,'paid')),'rosters',len(rosters))
  print('hits,lists,top ties,collisions',np.sum([r['hits']for r in rosters],0),sum(r['lists']for r in rosters),np.sum([r['ties']for r in rosters],0),np.sum([r['collisions']for r in rosters],0))
  for group in ('move','rank','swap'):
   gs=[r for r in g if r['attack']==group];print(group,len(gs),sum(array(gs,'wrong')),sum(array(gs,'poolWrong')))
  for w,law in [(0,'absent'),(1,'intact'),(2,'intact'),(1,'single'),(2,'single'),(1,'joint'),(2,'joint')]:
   for pol in (['shared','envelope']if not w else ['strict','returners','complete']):
    def filt(x):return [r for r in x if r['rule']==pol and r['law']==law and int(r['width'])==w]
    use=filt(b);z=filt([r for r in a if r['attack']=='clean'])
    s=[sum(array(use,c))for c in ['full','wrong','pooled','poolWrong','directed','errors','bits']]
    print(w,law,pol,*s,'control',sum(array(z,'full')),sum(array(z,'wrong')))
   if w and law!='joint':
    f=lambda p:np.array([int(r['full'])for r in b if r['rule']==p and r['law']==law and int(r['width'])==w])
    diff=(f('complete')-f('returners')).reshape(len(rosters),-1)
    assert diff.min()>=0
    print('group gains',np.sum(diff.sum(1)>0),diff.sum(1).min(),diff.sum(1).max(),'row',f('complete').reshape(len(rosters),-1).sum(1).min(),f('complete').reshape(len(rosters),-1).sum(1).max())
if __name__=='__main__':run()

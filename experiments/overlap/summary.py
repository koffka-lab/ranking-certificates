from pathlib import Path
import numpy as np,csv
D=Path(__file__).resolve().parent
def run(p=D):
 L=list(csv.DictReader((p/'Followup.csv').open()))
 for g in ('gait','ecg'):
  for mode in ('extra','ring','double'):
   for e in ['intact','single','joint']:
    a=[r for r in L if r['cohort']==g and r['mode']==mode and r['law']==e]
    m=[r for r in a if r['attack']!='clean']
    if m:print(g,mode,e,*[sum(int(r[k])for r in m)for k in ['full','wrong','pooled','poolWrong','collision']],min(int(r['nearest'])for r in m),sum(int(r['full'])for r in a if r['attack']=='clean'),sum(int(r['wrong'])for r in a if r['attack']=='clean'))
if __name__=='__main__':run()

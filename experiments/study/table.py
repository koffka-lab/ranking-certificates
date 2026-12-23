"""Regenerate typeset checkpoint rows from paired policy data."""
from pathlib import Path
import csv
D=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(D/'Budgets.csv')))
lines=[]
for tier,name in [('strict','Primary'),('linked','Secondary')]:
 for task in ['ordinary','target']:
  part=[r for r in rows if r['tier']==tier and r['design']==task]
  def curve(method,k):
   c='ok'if k=='panel'else 'wrong'
   return [sum(r[k]==c for r in part if int(r['t'])==i and r['policy']==method)for i in range(11)]
  for k in ('panel','point'):
   assert curve('adaptive',k)==curve('cut',k)
   for method in ('adaptive','fixed'):
    label=('Point on ' if k=='point' else '')+('adaptive / greedy'if method=='adaptive'else 'fixed')
    title=name+(' ordinary'if task=='ordinary'else' targeted') if k=='panel'and method=='adaptive'else ''
    lines.append(' & '.join([title,label,str(len(part)//33),*map(str,curve(method,k))])+r'\\')
  lines[-1]+=r'\hline'
Path('hpcurves.tex').write_text('\n'.join(lines)+'\n')

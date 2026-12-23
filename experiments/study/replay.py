"""Reproduce the sealed audit on a private CPU. --source also checks integrity and reruns all GPU ranks."""

def _directory(variable):
    # Configure input roots outside the checkout. No implicit directory lookup.
    import os
    from pathlib import Path
    value = os.environ.get(variable)
    if not value or not Path(value).is_absolute():
        raise RuntimeError(f"Set {variable} to an absolute directory")
    directory = Path(value).resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(variable)
    return directory

from pathlib import Path
import numpy as np,os,sys,tempfile,subprocess,shutil,hashlib,json
root=Path(__file__).resolve().parent
def main():
 if not __debug__:raise ValueError('Keep assertions enabled')
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 files=json.loads((root/'Lock.json').read_bytes())
 for f,d in files.items():assert hashlib.sha256((root/f).read_bytes()).hexdigest()==d,f
 with tempfile.TemporaryDirectory(dir=root)as td:
  dst=Path(td)
  for p in root.iterdir():
   if p.is_file()and p.suffix in ('.py','.md','.json','.ptx','.npz') and p.name not in ('Paths.json','Direct.json'):shutil.copy2(p,dst)
  def run(src):
   p=subprocess.run([sys.executable,'-I','-B',src],cwd=dst,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
   if p.returncode:print(p.stdout);p.check_returncode()
   print('PASS',src,flush=True)
  if '--source'in sys.argv:
   env['HEARTPRINT_SOURCE']=str(_directory('HEARTPRINT_SOURCE'))
   run('identity.py');run('score.py')
   old=json.loads((root/'Measured.json').read_bytes());new=json.loads((dst/'Measured.json').read_bytes())
   for i,(x,y)in enumerate(zip(old['cohorts'],new['cohorts'],strict=True)):
    for h in ('hits','ties','k','a','lists','peakCounts'):assert x[h]==y[h],h
    name='panel%d.npz'%i
    with np.load(root/name)as a,np.load(dst/name)as b:
     assert all(np.array_equal(a[k],b[k])for k in a.files)
   print('PASS GPU and CPU, all 44,032 lists and all panel keys equal',flush=True)
  run('audit.py');run('direct.py')
  for f in ('Cases.csv','Budgets.csv','Paths.json','Direct.json'):
   assert (dst/f).read_text()==(root/f).read_text(),f
  print('PASS 782 cases, 25,806 policy checkpoints, sealed paths and 2,393,520 counterfactuals')
if __name__=='__main__':main()

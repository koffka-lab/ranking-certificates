"""Rebuild the complete evaluation in an isolated temporary folder. Raw inputs only with --source."""
from pathlib import Path
import os,sys,tempfile,subprocess,concurrent.futures,json,hashlib,numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
def launch(script,*args):
 subprocess.run([sys.executable,'-I','-B',str(D/script),*args],check=True,cwd=D.parent,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
def main():
 if not __debug__:raise RuntimeError('Assertions required')
 for p,h in json.loads((D/'Locked.json').read_bytes()).items():
  assert hashlib.sha256((D/p).read_bytes()).hexdigest()==h,p
 if '--source'in sys.argv:launch('source.py')
 if '--locations'in sys.argv:launch('locations.py','--parallel')
 if '--worker'in sys.argv:
  import study
  out=Path(sys.argv[-2]);start=int(sys.argv[-1])
  for i in range(start,11,4):study.measure(i,out)
  return
 with tempfile.TemporaryDirectory(dir=D.parent)as d:
  u=Path(d)
  with concurrent.futures.ThreadPoolExecutor(max_workers=5)as pool:
   jobs=[pool.submit(launch,'verify.py'),pool.submit(launch,'long.py')]
   if '--full'in sys.argv:
    jobs.extend(pool.submit(launch,'replay.py','--worker',str(u),str(i))for i in range(4))
   for j in jobs:j.result()
  if '--full'in sys.argv:
   for i in range(11):
    for f in [f'case{i:02d}.json',f'rows{i:02d}.csv']:
     assert (D/f).read_bytes()==(u/f).read_bytes(),f
    with np.load(D/f'log{i:02d}.npz')as a,np.load(u/f'log{i:02d}.npz')as b:
     assert a.files==b.files
     for k in a.files:assert np.array_equal(a[k],b[k]),k
   print('All new paid histories, logs, rosters and decision rows regenerated.',flush=True)
   import report
   report.report(u)
   for f in ['Paired.json','Summary.csv']:
    assert (D/f).read_bytes()==(u/f).read_bytes()
 print('PASS independent concentrated-error replay and extended guard',flush=True)
if __name__=='__main__':main()

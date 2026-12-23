"""Run in a private extract. Use --source only when local recordings are available."""
from pathlib import Path
import sys,hashlib,subprocess,tempfile,json,numpy as np,os
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
def launch(script):
 subprocess.run([sys.executable,'-B','-I',str(D/script)],cwd=D.parent,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
def main():
 if not __debug__:raise RuntimeError('Must enable Python assertions')
 for p,h in json.loads((D/'Locked.json').read_bytes()).items():assert hashlib.sha256((D/p).read_bytes()).hexdigest()==h,p
 print('Pre-score design and scoring dependencies verified',flush=True)
 if '--source'in sys.argv:launch('source.py')
 launch('check.py');launch('limits.py')
 with tempfile.TemporaryDirectory(dir=D.parent)as tmp:
  p=Path(tmp)
  import summary
  if '--full'in sys.argv:
   import run
   run.run(p)
   for n in ['Decisions.csv','Cases.json','Overflow.json']:assert (D/n).read_bytes()==(p/n).read_bytes(),n
   for i in range(21):
    n=f'logs{i:02d}.npz'
    with np.load(p/n)as a,np.load(D/n)as b:
     assert set(a.files)==set(b.files)
     for k in a.files:assert np.array_equal(a[k],b[k])
   print('All histories and decisions reproduced exactly',flush=True)
  else:(p/'Decisions.csv').write_bytes((D/'Decisions.csv').read_bytes())
  summary.summarize(p)
  for n in ['Summary.csv','Paired.json']:assert (D/n).read_bytes()==(p/n).read_bytes()
 print('PASS corrupt intake and mixed review, independent decisions and limits')
if __name__=='__main__':main()

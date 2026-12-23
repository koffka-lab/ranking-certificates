from pathlib import Path
import subprocess,sys,json,hashlib,tempfile,os,numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import launch
def main():
 assert __debug__
 for f,h in json.loads((D/'Lock.json').read_bytes()).items():assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h,f
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 def run(name):subprocess.run([sys.executable,'-I','-B',str(D/name)],check=True,env=env)
 if '--source'in sys.argv:run('score_ids.py')
 if '--full'in sys.argv:
  with tempfile.TemporaryDirectory(dir=D.parent)as td:
   out=Path(td);launch.launch(out)
   paths=sorted(p.name for p in D.glob('t?_*.npz'))
   assert len(paths)==788 and paths==sorted(p.name for p in out.glob('t?_*.npz'))
   for f in paths:
    with np.load(D/f)as a,np.load(out/f)as b:
     assert a.files==b.files
     for k in a.files:assert np.array_equal(a[k],b[k]),(f,k)
   print('PASS all 788 acquisition histories, potential answers and 307320 policy runs regenerated',flush=True)
 run('check.py')
 print('PASS frozen holdout replay')
if __name__=='__main__':main()

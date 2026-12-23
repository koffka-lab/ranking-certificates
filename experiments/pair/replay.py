"""Offline replay from archived ordered lists. Only --source requires CUDA and local source files."""
import subprocess,sys,json,tempfile,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
def run(script):
 subprocess.run([sys.executable,'-I','-B',str(D/script)],cwd=D.parent,check=True)
def main():
 if not __debug__:raise RuntimeError('Run without Python optimization')
 locked=json.loads((D/'Locked.json').read_bytes())
 for rel,digest in locked.items():
  assert hashlib.sha256((D/rel).read_bytes()).hexdigest()==digest,rel
 print('Verified',len(locked),'pre-score items',flush=True)
 if '--source' in sys.argv:run('repeat.py')
 import rule
 assert rule.check_words()==json.loads((D/'Storage.json').read_bytes())
 run('verify_pair.py')
 run('stress.py')
 if '--full'in sys.argv:
  import test,prior,summarize
  with tempfile.TemporaryDirectory(dir=D.parent)as td:
   out=Path(td)
   test.run(out,D)
   prior.run(out)
   (out/'GPU.json').write_bytes((D/'GPU.json').read_bytes())
   summarize.report(out)
   for name in ['Trials.csv','Outcomes.csv','Ledger.json','Storage.json','Table.csv','Retrospective.csv']:
    assert (out/name).read_bytes()==(D/name).read_bytes(),name
   with np.load(out/'Paid.npz')as a,np.load(D/'Paid.npz')as b:
    assert set(a.files)==set(b.files)
    for k in a.files:assert np.array_equal(a[k],b[k])
   print('All transcripts, policies, storage, tables and historical comparisons reproduced.')
 print('PASS private intake replay')
if __name__=='__main__':main()

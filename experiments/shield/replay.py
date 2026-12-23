"""Private replay. CPU regeneration uses only the coded arrays. The source option needs CUDA and the original release."""
import json,hashlib,sys,tempfile
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replay():
 import trial,check,minimum
 for file,h in json.loads((D/'Before.json').read_bytes()).items():
  assert sha(D/('ArchivedFeatures.txt'if file=='features.py'else file))==h,file
 if '--source'in sys.argv:
  import repeat
  repeat.run()
 if '--full'in sys.argv:
  with tempfile.TemporaryDirectory(dir=D.parent)as tmp:
   out=Path(tmp);trial.run(out,D);minimum.run(out,D)
   for x in ['Cases.csv','Paths.json','Budgets.csv','Minimum.csv','Witnesses.json']:assert sha(D/x)==sha(out/x),x
   print('PASS regenerated paths, outcomes, costs and optimal all-consistent witnesses',flush=True)
 assert check.run()==json.loads((D/'Verification.json').read_bytes())
 print('PASS direct scores, within-record replies, earliest stops and matched costs',flush=True)
if __name__=='__main__':replay()

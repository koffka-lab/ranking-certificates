from pathlib import Path
import sys,tempfile,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import screen,score
try:
 with tempfile.TemporaryDirectory(dir=D.parent)as d:
  u=Path(d)
  screen.ecg(u);screen.gaze(u)
  for f in ['Eye.json','ECG.json']:assert (u/f).read_bytes()==(D/f).read_bytes()
  score.score(u,u)
  for a,b in zip(*[json.loads((x/'Scored.json').read_bytes())['boards']for x in (D,u)],strict=True):
   assert all(a[k]==b[k]for k in a if k!='maxerr')
  print("PASS both source selections, signal digests, GPU / CPU lists, permutations, hits and ties")
finally:score.device.close()

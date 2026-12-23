"""Verify the necessity of the two-view scan on a deliberately constructed three-view transcript."""
from pathlib import Path
import itertools,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'checks'))
from boards import boards
q=n=3
yes=paid=truth=alt=0
for i,j in itertools.product(range(q),repeat=2):
    shift=9*(3*i+j)
    r,c=int(i==2),int(j==2)
    x,y=(r,0)if j!=2 else (0,0)
    truth|=1<<shift;alt|=1<<(shift+3*r+c)
    yes|=1<<(shift+3*x+y);paid|=1<<(shift+3*x+y)
    if i*j==0:
        for u,v in itertools.product(range(n),repeat=2):
            if x!=u and y!=v:paid|=1<<(shift+3*u+v)
def cost(z):return ((z^yes)&paid).bit_count()
def change(z):return bool((z>>72)&((1<<4)|(1<<5)))
assert cost(truth)==2 and cost(alt)==3 and change(alt) and not change(truth)
allz=list(boards(3,3))
ok=[b for _,b in allz if cost(b)<=3]
assert all(not change(b)for b in ok if cost(b)<3 or (b^truth).bit_count()==6)
stats={'boards':len(allz),'within2':sum(cost(b)<3 for b in ok),'within3':len(ok),'changed':sum(map(change,ok))}
print(stats);Path("Illustration.json").write_text(json.dumps(stats,indent=2))


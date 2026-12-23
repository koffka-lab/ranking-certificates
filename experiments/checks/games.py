"""Independent checks. No import from the paper's verification programs."""
import itertools as it,math,functools,collections,json
from pathlib import Path
def grouped(rows):
    if not rows:
        yield ();return
    x,*tail=rows
    for h in grouped(tail):
        yield ((x,),)+h
        for j,b in enumerate(h):
            if j and b==h[j-1]:continue
            yield tuple(sorted(h[:j]+h[j+1:]+(tuple(sorted(b+(x,))),)))
def canonical(game):
    return tuple(sorted(tuple(sorted((s,u)for s,u in g if s>0))for g in game if any(s>0 for s,u in g)))
@functools.cache
def tree(game):
    if len(game)<2:return 0
    best=99999
    for a,c in enumerate(game):
        for b,(s,u)in enumerate(c):
            if u==0:continue
            child=[]
            for reply in [0,1]:
                # Persistent evidence is consumed, including the last reply for that slot.
                Y=canonical([[(t-int(((i,j)==(a,b))!=reply),v-int((i,j)==(a,b)))for j,(t,v)in enumerate(row)]for i,row in enumerate(game)])
                child.append(tree(Y))
            best=min(best,1+max(child))
    return best
@functools.cache
def offline(game):
    # Enumerate the largest remaining allowance in each class using raw slot counts.
    # For one class try every possible private batch across its members.
    if len(game)<2:return 0
    def raw(row):
        d={-99999:0}
        for s,u in row:
            nd={}
            for a,c in d.items():
                for z in range(u+1):
                    m=max(a,s-z);nd[m]=min(nd.get(m,99999),c+z)
            d=nd
        return d
    options=[raw(row)for row in game]
    @functools.cache
    def tail(i,limit):
        if i==len(game):return 0
        return min([99999]+[z+tail(i+1,min(limit,1-r))for r,z in options[i].items()if r<=limit])
    return tail(0,99999)
def short(game):
    g=[(i,*t)for i,G in enumerate(game)for t in G]
    y=max(t[-1]for t in g)
    B=99999
    for a in range(len(game)):
        for h in range(1,max(s for i,s,u,f in g if i==a)+1):
            z=[max(0,s-h)if i==a else s+h-1 for i,s,u,f in g]
            if all(t<=u for t,(_,_,u,_)in zip(z,g)):B=min(B,sum(z))
    def surplus(a,v):
        w=[n for n,x in zip(v,g)if x[0]==a]
        return sum(w)-max(w)
    s=[x[1]for x in g]
    R=max(surplus(i,s)for i in range(len(game)))
    A=set()
    for p,(a,b,u,c)in enumerate(g):
        if c<y:continue
        h=min(max(z for i,z,_,_ in g if i!=a),max(0,u-b+1))
        w=[max(0,z-h)if i!=p else 1 for i,z in enumerate(s)]
        D=sum(min(h,z) for i,z in enumerate(s) if i!=p)-h
        A.add(sum(s)-1-min(R,max(surplus(a,s),D+surplus(a,w))))
    assert len(A)==1
    return A.pop(),B
def histories(q):
    # c_i = C + Y - y_i + n_i, r = C + Y - q. C accounts for all constant errors.
    # This includes a necessary-condition superset. Some states need not be realizable.
    for r in range(2-q,q):
        f=sorted((y-n-r,q-y-n,y) for y in range(1,q)for n in range(q-y+1)if 0<=n+r<y)
        def gen(i,left,slots):
            if len(slots)>1:yield tuple(slots)
            for j in range(i,len(f)):
                if f[j][-1]<=left:yield from gen(j,left-f[j][-1],slots+[f[j]])
        yield from gen(0,min(q,q+r),[])
def test(q):
    N=common=tied=0;Amax=Bmax=0
    for row in histories(q):
        for G in set(grouped(row)):
            game=canonical([[(s,u)for s,u,_ in L]for L in G])
            if len(game)<2:continue
            A,B=short(G)
            assert (A,B)==(tree(game),offline(game)),(G,A,B,tree(game),offline(game))
            Amax=max(A,Amax);Bmax=max(B,Bmax)
            common+=int(sum(t[-1]for t in row)<q or any(s!=2*y+u-q for s,u,y in row))
            tied+=int(len(G)<len(row));N+=1
    assert (Amax,Bmax)==(q-1,q-1+(q-3)**2//8)
    return dict(q=q,cases=N,beyond_simple=common,grouped=tied,Amax=Amax,Bmax=Bmax)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    rows=[]
    for q in range(2,9):
        d=test(q);print(d,flush=True);rows.append(d)
    Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2))

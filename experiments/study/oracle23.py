"""Value by exhaustive search only. No call to acquisition, previous depth solvers or the analytic bounds."""
import itertools,functools
from functools import lru_cache
def partition(c):
    ans={}
    return tuple(ans.setdefault(x,len(ans))for x in c)
def key(s,u,g):
    # Equal live weights and output partitions give the same tree after renaming. Remove dead hypotheses.
    groups={}
    for i,(w,t)in enumerate(zip(s,u)):
        if w>0:groups.setdefault(g[i],[]).append((int(w),int(t)))
    return tuple(sorted(tuple(sorted(H))for H in groups.values()))
@lru_cache(None)
def calculate(K):
    if len(K)<2:return (0,0)
    V=[(i,w,u)for i,R in enumerate(K)for w,u in R]
    L=len(V);weights=tuple(w for i,w,u in V);caps=tuple(u for i,w,u in V);cls=tuple(i for i,w,u in V)
    live=(1<<L)-1
    # Exact binary comparisons. A negative charges the tested candidate, a positive charges every other one.
    # Explicitly retain every capacity, including asymmetric exhausted slots.
    @lru_cache(None)
    def value(R,U):
        active=[i for i,w in enumerate(R)if w]
        if len({cls[i]for i in active})<=1:return 0
        best=10**5
        for i in active:
            if not U[i]:continue
            left=list(U);left[i]-=1
            worst=0
            for b in [0,1]:
                z=list(R)
                for j in active:
                    if (j==i)!=b:z[j]-=1
                nxt=tuple(c if a else 0 for c,a in zip(left,z))
                worst=max(worst,1+value(tuple(z),nxt))
                if worst>=best:break
            best=min(worst,best)
        return best
    # Search the size of a fixed plan by infeasible response pairs. Branch on both ways to improve one violation.
    pairs=[(i,j)for i,j in itertools.combinations(range(L),2)if cls[i]!=cls[j]]
    @lru_cache(None)
    def nonadaptive(t):
        for i,j in pairs:
            if t[i]+t[j]<=weights[i]+weights[j]-2:
                options=[]
                for k in [i,j]:
                    if t[k]<caps[k]:
                        z=list(t);z[k]+=1;options.append(1+nonadaptive(tuple(z)))
                return min(options,default=10**5)
        return 0
    a=value(weights,caps);b=nonadaptive((0,)*L);value.cache_clear();nonadaptive.cache_clear()
    return a,b
def exact(s,u,g):return calculate(key(s,u,g))
def installed_plan_depth(s,u,g,options,spec,next_choice):
    # Enumerate both answers from every reachable state under the installed policy.
    @lru_cache(None)
    def go(w,paid,positive):
        if len({g[i]for i,x in enumerate(w)if x})<2:return 0
        avail=[v[t:]for v,t in zip(options,paid)]
        which=next_choice(w,g,avail,spec,positive)
        assert w[which]and avail[which]
        nxt=list(paid);nxt[which]+=1
        branches=[]
        for bit in (True,False):
            remain=tuple(max(0,r-int((i==which)!=bit))for i,r in enumerate(w))
            branches.append(go(remain,tuple(nxt),positive+int(bit and which==spec[0])))
        return 1+max(branches)
    d=go(tuple(s),(0,)*len(s),0);go.cache_clear()
    return d

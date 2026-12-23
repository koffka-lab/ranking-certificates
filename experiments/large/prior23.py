"""Candidate closed form on the initial states produced by greedy matching. No decision tree used."""
def result(s,u,g):
    if len(set(g))<2:return 0
    S=sum(s);groups=[[i for i,b in enumerate(g)if b==v]for v in set(g)]
    z=max(sum(s[i]for i in H)-max(s[i]for i in H)for H in groups)
    for p in range(len(g)):
        P=[i for i,v in enumerate(g)if v==g[p]]
        Q=[i for i,v in enumerate(g)if v!=g[p]]
        h=min(max(s[i]for i in Q),max(0,u[p]-s[p]+1))
        a=sum(min(s[i],h)for i in Q)-h+sum(s[i]for i in P)-max([s[p]]+[s[i]-h for i in P])
        z=min(z,a)
    return S-1-z


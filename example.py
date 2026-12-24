"""Nine-view synthetic stress test. No study records or model weights required.

The two sides have six and two slots per view and one returner. In the first
left view the returner can occupy any one of five slots. This construction
is an additional check of the comparator, separate from measured data.
"""
from functools import cache
from itertools import product
import numpy as np
from acquisition import Paid, collect, crosses, decode_slots
from certificates import canonical, closed_form, search, batch_search
from policy import act


def labelled_game():
    q, a, d = 9, 6, 2
    apparent = (0,1,2,3,4,4,4,4,4)
    truth = np.zeros((q*q,a,d), dtype=np.int8)
    truth[:,0,0] = 1
    truth[:q,0,0] = 0
    truth[:q,4,0] = 1
    answers = truth.copy()
    priority = []
    for edge in range(q*q):
        order = list(range(a*d))
        if edge < q:
            i = apparent[edge]
            answers[edge,i,0] = 1
            order.remove(i*d)
            order.insert(0,i*d)
        priority.append(order)
    assert np.count_nonzero(truth != answers) == 4
    reader = Paid(answers)
    overlap, _ = collect(reader,q,priority)
    maps = crosses(reader.X,q,overlap)
    assert overlap == 1 and len(maps) == 5
    weights, caps, labels, tests = [], [], [], []
    # For reverse probes in panels 0..4 one of the methods nominates
    # slot j and the other nominates a spare (5). All other results tie.
    for key,cost in maps.items():
        x = decode_slots(key,q).ravel()
        i = int(x[0])
        assert np.all(x[1:]==0)
        h0 = sum(i == (j if j < 3 else 5) for j in range(5))
        h1 = sum(i == (j if j >= 3 else 5) for j in range(5))
        assert h0+h1==1
        labels.append(int(h1>h0))
        weights.append(q-cost)
        tests.append([(e,i,0) for e in range(q) if reader.X[e,i,0]<0])
        caps.append(len(tests[-1]))
    assert tuple(weights)==(1,1,1,1,5)
    assert tuple(caps)==(8,8,8,8,4)
    assert tuple(labels)==(0,0,0,1,1)
    old = reader.X.copy()
    for fixed in (True,False):
        reader.X[:] = old
        queries, winner = act(weights,caps,weights,labels,tests,reader,fixed)
        assert labels[winner]==1 and len(queries)<=7
    return tuple(weights),tuple(caps),tuple(labels)


def independent_depths(w, capacity, labels):
    # Keep the original slot names and charge a mismatch vector directly.
    # A pattern of yes/no replies is feasible if any slot still fits.
    @cache
    def tree(remaining, spent):
        live = [i for i,v in enumerate(w) if spent[i]<v]
        if len({labels[i] for i in live})<=1:
            return 0,0,0
        options = []
        for i in live:
            if remaining[i]==0:
                continue
            sep = sum((labels[j]!=labels[k]) and ((j==i)!=(k==i))
                      for j in live for k in live if j<k)
            rest = tuple(u-(j==i) for j,u in enumerate(remaining))
            children = []
            for reply in (0,1):
                errors = tuple(min(w[j], v+((j==i)!=reply)) for j,v in enumerate(spent))
                children.append(tree(rest,errors))
            options.append((sep,*(1+max(p) for p in zip(*children))))
        if not options:
            raise ValueError("Unresolved with no informative question")
        count = [v for v in options if v[0]==max(t[0] for t in options)]
        return min(v[1] for v in options),min(v[2] for v in count),max(v[3] for v in count)
    return tree(capacity,(0,)*len(w))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    w,u,g = labelled_game()
    classes = [[(s,c,s) for s,c,x in zip(w,u,g) if x==i] for i in (0,1)]
    state = canonical(classes)
    assert closed_form(classes)==(7,7)
    assert batch_search(state)==7
    assert search(state)==independent_depths(w,u,g)==(7,8,8)
    # Check every length-7 binary word for a concrete fixed solution.
    order = (0,1,2,4,4,4,4)
    for word in product((0,1), repeat=len(order)):
        possible = {g[j] for j in range(5)
                    if sum((i==j)!=b for i,b in zip(order,word)) < w[j]}
        assert len(possible)<=1
    print("Synthetic example passed. Optimal adaptive 7, batch 7, Count 8 for every tie policy.")

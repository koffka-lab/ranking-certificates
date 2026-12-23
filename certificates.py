"""Exact budgets and independent tree search for follow-up after acquisition.

A slot is (weight, capacity, accepted positives). Group slots by output.
Only call closed_form on an initial list from the acquisition in the paper.
The recursion also works on reachable intermediate states. Standard library.
"""
from functools import cache


def surplus(row):
    return sum(row) - max(row, default=0)


def closed_form(classes):
    """Theorem 4 and Proposition 3. Return minimax depth and batch size."""
    if len(classes) < 2:
        return 0, 0
    slots = [(k, *v) for k, row in enumerate(classes) for v in row]
    batch = []
    for k, row in enumerate(classes):
        for gap in range(1, max(v[0] for v in row) + 1):
            counts = [max(0, s-gap) if i == k else s+gap-1 for i,s,u,y in slots]
            if all(z <= v[2] for z,v in zip(counts, slots)):
                batch.append(sum(counts))
    reserves = [surplus([s for s,u,y in row]) for row in classes]
    total = sum(v[1] for v in slots)
    peak = max(v[3] for v in slots)
    answers = set()
    for p, (k,s,u,y) in enumerate(slots):
        if y != peak:
            continue
        outside = max(a for i,a,b,c in slots if i != k)
        h = min(outside, max(0, u-s+1))
        gain = sum(min(a,h) for j,(_,a,_,_) in enumerate(slots) if j != p)-h
        residual = [1 if j == p else max(0,a-h)
                    for j,(i,a,b,c) in enumerate(slots) if i == k]
        limit = max(reserves[k], gain + surplus(residual))
        answers.add(total - 1 - min(max(reserves),limit))
    if len(answers) != 1 or not batch:
        raise ValueError("Inconsistent initial state")
    return answers.pop(), min(batch)


def canonical(classes):
    """Forget slot order, empty classes and initial positive counts."""
    rows = [tuple(sorted((slot[0], slot[1]) for slot in row if slot[0]))
            for row in classes]
    return tuple(sorted(row for row in rows if row))


def successor(state, group, index, yes):
    rows = []
    for k, row in enumerate(state):
        new = []
        for j, (weight, cap) in enumerate(row):
            asked = (group, index) == (k, j)
            weight -= int(yes != asked)
            if weight:
                new.append((weight, cap-int(asked)))
        if new:
            rows.append(tuple(sorted(new)))
    return tuple(sorted(rows))


@cache
def search(state):
    """Optimal depth, best Count tie policy, and worst Count tie policy.

    Questions isolate one live slot. Count maximizes the number of separated
    candidate pairs with different outputs. This minimizes the size of the
    selected slot's class among slots with a test left.
    """
    if len(state) <= 1:
        return (0,0,0)
    choices = []
    for i, row in enumerate(state):
        if i and row == state[i-1]:
            continue
        for j, (s,u) in enumerate(row):
            if not u or (j and row[j-1] == (s,u)):
                continue
            left, right = [search(successor(state,i,j,b)) for b in (False,True)]
            choices.append((len(row), *(1+max(a,b) for a,b in zip(left,right))))
    if not choices:
        raise ValueError("No informative question left at a disputed state")
    smallest = min(c[0] for c in choices)
    allowed = [c for c in choices if c[0] == smallest]
    return min(c[1] for c in choices), min(c[2] for c in allowed), max(c[3] for c in allowed)


@cache
def batch_search(state):
    """Independent integer search using cross-class distance constraints."""
    # For each class, record all attainable maximum unbought weights
    # (including negative shortfalls) and their least total costs.
    if len(state) < 2:
        return 0
    plans = {None:0}
    for row in state:
        possible = {None:0}
        for s,u in row:
            nxt = {}
            for a,c in possible.items():
                for z in range(u+1):
                    b = s-z if a is None else max(a,s-z)
                    nxt[b] = min(nxt.get(b,float("inf")),c+z)
            possible = nxt
        joined = {}
        for a,c in plans.items():
            for b,d in possible.items():
                if a is None or a+b <= 1:
                    w = b if a is None else max(a,b)
                    joined[w] = min(joined.get(w,float("inf")),c+d)
        plans = joined
    return min(plans.values())


def sufficient(state):
    repeated = [row for row in state if len(row) > 1]
    if not repeated:
        return True
    if len(repeated) != 1:
        return False
    second = repeated[0][-2][0]
    return all(row[0][1]-row[0][0] >= second for row in state if len(row)==1)


def indexed_depth(slots, labels):
    """Keep initial slot order. Break Count ties by lowest surviving index."""
    @cache
    def solve(live):
        if len({labels[i] for i,s,u in live}) < 2:
            return 0
        eligible = [i for i,s,u in live if u]
        pick = min(eligible, key=lambda i: sum(labels[i]==labels[j] for j,_,_ in live))
        depths = []
        for reply in (False,True):
            child = []
            for j,s,u in live:
                new = s-int((j==pick) != reply)
                if new:
                    child.append((j,new,u-int(j==pick)))
            depths.append(solve(tuple(child)))
        return 1+max(depths)
    result = solve(tuple((i,s,u) for i,(s,u,*_) in enumerate(slots)))
    solve.cache_clear()
    return result

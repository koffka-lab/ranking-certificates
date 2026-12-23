"""Enumerate synthetic histories for Supplement Table I and test Count."""
from certificates import canonical, search, closed_form, batch_search, sufficient


def populations(q):
    # Partition q accepted positives. Each y has n paid negatives.
    def visit(remaining, low, prior):
        if not remaining:
            if len(prior) > 1:
                yield prior
            return
        for y in range(low[0], remaining+1):
            for n in range(low[1] if low[0] == y else 0, min(y, q-y+1)):
                yield from visit(remaining-y, (y,n), prior+((y-n,q-y-n,y),))
    yield from visit(q, (1,0), ())


def groupings(slots):
    states = {()}
    for slot in slots:
        extended = set()
        for state in states:
            extended.add(tuple(sorted(state+((slot,),))))
            for i, row in enumerate(state):
                if i and state[i-1] == row:
                    continue
                new = tuple(sorted(row+(slot,)))
                extended.add(tuple(sorted(state[:i]+(new,)+state[i+1:])))
        states = extended
    return sorted(g for g in states if len(g)>1)


def audit(q):
    count = merged = gaps = max_a = max_b = covered = poor = forced = 0
    first = None
    for population in populations(q):
        for groups in groupings(population):
            state = canonical(groups)
            a, best, worst = search(state)
            b = batch_search(state)
            assert (a,b) == closed_form(groups), groups
            assert a <= best <= worst
            if sufficient(state):
                covered += 1
                assert a == worst, groups
            count += 1
            merged += len(groups) < len(population)
            gaps += a < b
            max_a, max_b = max(max_a,a), max(max_b,b)
            poor += a < worst
            forced += a < best
            if first is None and a < best:
                first = groups, (a,best,worst)
    assert (max_a, max_b) == (q-1,q-1+(q-3)**2//8)
    return (q,count,merged,gaps,max_a,max_b,covered,poor,forced), first


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without -O")
    print("q cases grouped A<B max_A max_B sufficient adverse_loss best_tie_loss")
    rows = []
    first_failure = None
    for q in range(2,12):
        row, example = audit(q)
        rows.append(row)
        print(*row, flush=True)
        if example and first_failure is None:
            first_failure = q, example
    totals = tuple(sum(r[i] for r in rows) for i in (1,2,3,6,7,8))
    assert totals[:3] == (25020,23302,4277)
    print("Totals (excluding maxima)", *totals)
    print("First loss even with optimal Count tie choices", first_failure)

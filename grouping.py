"""Decision checks for known or incomplete grouping within each visit.

Every column of a candidate slot matrix represents one proposed returner.
Group labels have separate namespaces on the two sides. Neither their values
nor their ordering is compared between sides. No cross-visit key is an input.
"""
from collections import Counter
import numpy as np


def cross_indices(q):
    return list(range(q)) + list(range(q, q*q, q))


def check_groups(sides, q):
    for a in sides:
        if a.ndim != 2 or a.shape[0] != q or not np.array_equal(
                np.sort(a, axis=1), np.broadcast_to(np.arange(a.shape[1]), a.shape)):
            raise ValueError("Each view must be a permutation of local recording labels")


def majority(accepted, sides):
    """Use only the exhausted cross. Return a map in local labels, or None.

    The entries in accepted are ordered by cross_indices. Each panel is
    an iterable of accepted (row, column) pairs. The guarantee requires
    correct groups, a common roster and at most q-1 wrong answers.
    """
    left, right = sides
    q = len(left)
    check_groups(sides, q)
    if q < 2 or len(accepted) != 2*q-1:
        raise ValueError("Incomplete cross")
    votes = Counter()
    for e, panel in zip(cross_indices(q), accepted):
        links = tuple(sorted((int(left[e//q, i]), int(right[e%q, j])) for i, j in panel))
        if len({a for a, b in links}) != len(links) or len({b for a, b in links}) != len(links):
            raise ValueError("Panel is not a matching")
        votes[links] += 1
    links, count = votes.most_common(1)[0]
    if count < q or not 0 < len(links) < min(left.shape[1], right.shape[1]):
        return None
    return links


def disagreement_views(slots, sides):
    """Return views whose deletion makes this candidate compatible.

    If all labels agree for every aligned returner, every deletion is valid.
    An empty set means no single deletion can restore compatibility.
    """
    q = len(sides[0])
    allowed = set(range(2*q))
    trusted = []
    for b, labels in enumerate(sides):
        rows = slots[b*q:(b+1)*q]
        z = labels[np.arange(q)[:, None], rows]
        same = bool(np.all(z == z[0]))
        trusted.append(same)
        if not same:
            keep = set()
            for j in range(q):
                other = np.delete(z, j, axis=0)
                if np.all(other == other[0]):
                    keep.add(b*q+j)
            allowed &= keep
    return tuple(trusted), allowed


def supports(candidates, sides):
    """Subset indices. A missing view is known. An unreliable view is unknown."""
    q = len(sides[0])
    check_groups(sides, q)
    keep = {k: set() for k in ('none', 'left', 'right', 'both', 'unknown')}
    deleted = [set() for _ in range(2*q)]
    for i, slots in enumerate(candidates):
        (l, r), omissions = disagreement_views(slots, sides)
        keep['none'].add(i)
        for name, ok in [('left', l), ('right', r), ('both', l and r), ('unknown', bool(omissions))]:
            if ok:
                keep[name].add(i)
        for v in omissions:
            deleted[v].add(i)
    return keep, deleted


def cap_check(errors, b):
    """Simulated independent custodian. Audit one fixed transcript.

    'errors' contains booleans supplied only inside the simulated custodian.
    The auditor would receive one bit. Return work separately for evaluation.
    """
    n = len(errors)
    if b < 0:
        raise ValueError("Invalid allowance")
    if n <= b:
        return True, 0
    wrong = 0
    for i, flag in enumerate(errors, 1):
        wrong += int(flag)
        if wrong > b:
            return False, i
        if wrong+n-i <= b:
            return True, i
    raise RuntimeError("Unreachable")

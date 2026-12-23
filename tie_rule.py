"""Count with a deterministic weight-based tie rule, fixed before the ECG test."""
from collections import Counter


def choose(weights, capacity, labels, weighted=True):
    sizes, mass = Counter(), Counter()
    candidates = []
    for i, (w, cap, label) in enumerate(zip(weights, capacity, labels, strict=True)):
        if w > 0:
            sizes[label] += 1
            mass[label] += w
            if cap > 0:
                candidates.append(i)
    def key(i):
        label, w = labels[i], weights[i]
        size = sizes[label]
        if not weighted:
            return (size, i)
        return (size, -w if size == 1 else mass[label], -w, i)
    return min(candidates, key=key)

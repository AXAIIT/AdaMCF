"""Experimental online projection. No implicit activation in other runners."""

import sys
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "strict"))
from guard import DENSE, EDGES, TARGET, aggregate, possible, ranked, widths

KEY = "tight_live56"
TARGET[KEY] = DENSE * np.array([0.49, 0.44])
ARMS = ("G21", "S", "C", "B", "A")


def require():
    if sys.argv[1:2] != ["--strict-train56"] or not __debug__:
        raise SystemExit(
            "Explicit strict-budget experiment only. Notify user before using."
        )


def project(used, raw, scores, cache):
    """Forbid adding shared groups not in this proposal. Minimize swaps, then score."""
    if possible(widths(used | set(raw)), KEY):
        return raw
    shared = [j for j in raw if j >= 1008]
    original = set(raw)
    ids = ranked(used, scores)
    q = len(raw)
    want = np.histogram([j for j in raw if j < 1008], bins=EDGES)[0]
    groups = [ids[(ids >= a) & (ids < b)][:q] for a, b in pairwise(EDGES)]
    best = None
    for n in range(len(shared), -1, -1):
        if best and len(shared) - n > best[0]:
            break
        for keep in combinations(shared, n):
            w = widths(used | set(keep))
            if min(w) < 1:
                continue
            outputs = tuple(w[-3:])
            if outputs not in cache:
                avail = possible(w, KEY, True)
                cache[outputs] = np.unique(np.minimum(aggregate(w) - avail, q), axis=0)
            limits = cache[outputs]
            if not len(limits):
                continue
            missed = np.maximum(want - limits, 0).sum(axis=1)
            need = int(missed.min()) + len(shared) - n
            if best and need > best[0]:
                continue
            for limit in limits[missed == missed.min()]:
                cand = np.concatenate([g[:v] for g, v in zip(groups, limit)])
                internal = cand[np.lexsort((cand, scores[cand]))[: q - n]]
                selected = tuple(sorted([*keep, *map(int, internal)]))
                assert len(selected) == q and len(original - set(selected)) == need
                option = (
                    need,
                    float(scores[list(selected)].sum(dtype=np.float64)),
                    selected,
                )
                if best is None or option < best:
                    best = option
    assert best and possible(widths(used | set(best[2])), KEY)
    return best[2]

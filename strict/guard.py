"""Offline-only dual resource constraints. Does not register any training hooks."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase13"))
import itertools

from cost56 import profile

DENSE = np.array([255231232, 853018], dtype=np.int64)
TARGET = {"G": np.array([124723968, 382362]), "P": DENSE * np.array([0.50, 0.45])}
EDGES = [0, 144, 176, 432, 496, 1008]
BLOCKS = np.repeat(np.arange(27), [16] * 9 + [32] * 9 + [64] * 9)
CAP = np.array([144, 32, 256, 64, 512])


def authorize():
    if sys.argv[1:2] != ["--strict-offline"] or not __debug__:
        raise SystemExit(
            "Strict-budget sandbox only. Notify user first; pass --strict-offline with assertions enabled."
        )


def widths(used):
    mask = np.ones(1072, dtype=int)
    mask[list(used)] = 0
    return np.array(
        [
            *np.bincount(BLOCKS, weights=mask[:1008]),
            mask[1032:1048].sum(),
            mask[1024:1056].sum(),
            mask[1008:].sum(),
        ],
        dtype=int,
    )


def aggregate(w):
    return np.array([sum(w[:9]), w[9], sum(w[10:18]), w[18], sum(w[19:27])])


def resources(w):
    p = profile(list(map(int, w)))
    return np.array([p["flops"], p["params"]])


def band(key):
    return 0.0025 if str(key).startswith("tight_") else 0.005


def within(w, key):
    return bool((np.abs(resources(w) - TARGET[key]) <= DENSE * band(key)).all())


def cost(x, outputs):
    a, b, c = map(int, outputs)
    p = np.array([18 * a, 9 * (a + b), 18 * b, 9 * (b + c), 18 * c], np.int64)
    area = np.array([1024, 256, 256, 64, 64])
    return np.array(
        [
            2 * 1024 * (27 * a + 4 * a) + 72 * (1024 * a + 256 * b + 64 * c) + 20 * c,
            29 * a + 18 * (a + b + c) + 10 * c + 10,
        ]
    ) + x @ np.stack([(2 * p + 8) * area, p + 2], axis=1)


@lru_cache(maxsize=12)
def pool(outputs, key):
    # Enumerate three dimensions and solve the two integer intervals for the fourth.
    total = 536 - outputs[-1]
    x, y, z = np.mgrid[9:145, 1:33, 1:65].reshape(3, -1)
    start = np.column_stack([x, y, x * 0, z, total - x - y - z])
    basis = cost(start, outputs)
    delta = cost(np.array([0, 0, 1, 0, -1]), outputs) - cost(
        np.zeros(5, dtype=int), outputs
    )
    lower = np.maximum(8, start[:, 4] - 512)
    upper = np.minimum(256, start[:, 4] - 8)
    for j in range(2):
        l = int(np.ceil(TARGET[key][j] - DENSE[j] * band(key))) - basis[:, j]
        h = int(np.floor(TARGET[key][j] + DENSE[j] * band(key))) - basis[:, j]
        if delta[j] == 0:
            upper[(l > 0) | (h < 0)] = -1
            continue
        if delta[j] < 0:
            l, h = h, l
        lower = np.maximum(lower, -((-l) // delta[j]))
        upper = np.minimum(upper, h // delta[j])
    n = np.maximum(0, upper - lower + 1)
    idx = np.repeat(np.arange(len(n)), n)
    t = lower[idx] + np.arange(len(idx)) - (n.cumsum() - n)[idx]
    result = start[idx]
    result[:, 2] += t
    result[:, 4] -= t
    assert np.all(abs(cost(result, outputs) - TARGET[key]) <= DENSE * band(key))
    return np.ascontiguousarray(result.T, dtype=np.int16)


def possible(w, key, full=False):
    if min(w) < 1:
        return np.empty((0, 5), int)
    x = aggregate(w)
    p = pool(tuple(w[-3:]), key)
    if not full and np.any((p[:, ::997] <= x[:, None]).all(axis=0)):
        return True
    good = (p <= x[:, None]).all(axis=0)
    return p[:, good].T if full else bool(good.any())


def ranked(used, scores):
    free = np.ones(1008, bool)
    free[[i for i in used if i < 1008]] = False
    for a, b in zip(
        np.r_[0, np.flatnonzero(np.diff(BLOCKS)) + 1],
        np.r_[np.flatnonzero(np.diff(BLOCKS)) + 1, 1008],
    ):
        ids = np.flatnonzero(free[a:b]) + a
        assert len(ids)
        free[ids[::-1][np.argmax(scores[ids[::-1]])]] = False
    ids = np.argsort(scores[:1008], kind="stable")
    return ids[free[ids]]


def repair(used, scores, q, key, available=None, *, restricted=False):
    """Fix shared bits. Top-q by score, minimize replacements then score sum."""
    ids = ranked(used, scores)
    raw = ids[:q]
    w = widths(used)
    x = aggregate(w)
    rem = x - np.histogram(raw, bins=EDGES)[0]
    if restricted and available is None:
        raise ValueError("restricted pool missing")
    if (
        (available <= rem).all(axis=1).any()
        if restricted
        else possible(widths(used | set(raw)), key)
    ):
        return tuple(sorted(map(int, raw))), 0
    if available is None:
        available = possible(w, key, True)
    if not len(available):
        return None, None
    # For a feasible final width u, x-u caps today's deletion counts.
    # Excess over each cap is compulsory; fill the rest by lowest scores.
    caps = x - available
    deficits = np.maximum(available - rem, 0).sum(axis=1)
    minimum = int(deficits.min())
    caps = np.unique(np.minimum(caps[deficits == minimum], q), axis=0)
    assert 0 < minimum <= q
    groups = [ids[(ids >= a) & (ids < b)] for a, b in itertools.pairwise(EDGES)]
    if q == 536 - len(used):
        sums = sum(
            np.r_[0.0, np.cumsum(scores[g], dtype=np.float64)][caps[:, i]]
            for i, g in enumerate(groups)
        )
        limits = caps[sums.argmin()]
    else:
        best = None
        for limit in caps:
            candidates = np.concatenate([g[:v] for g, v in zip(groups, limit)])
            keep = candidates[np.lexsort((candidates, scores[candidates]))[:q]]
            value = (float(scores[keep].sum(dtype=np.float64)), tuple(sorted(keep)))
            if best is None or value < best:
                best = value
                limits = limit
    candidates = np.concatenate([g[:v] for g, v in zip(groups, limits)])
    kept = candidates[np.lexsort((candidates, scores[candidates]))[:q]]
    assert len(kept) == q and len(set(raw) - set(kept)) == minimum
    assert possible(widths(used | set(kept)), key)
    return tuple(sorted(map(int, kept))), minimum

"""Single source of truth for virtual and committed structural decisions."""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class Plan:
    quota: int
    raw: list
    selected: list
    local: dict
    gap: Optional[float]
    remaining: int
    weights: Optional[list] = None

    @property
    def shortfall(self):
        return self.quota - len(self.selected)


def select(scores, groups, used, quota, divisible):
    """Rank unused IDs by (score, ID). Trim each layer's worst proposals
    until retention constraints hold. With unit divisibility reserve the
    highest ranked survivor per layer before allocating the quota.
    """
    scores = np.asarray(scores)
    quota, divisible = int(quota), int(divisible)
    if scores.ndim != 1 or not np.isfinite(scores).all() or quota < 0 or divisible < 1:
        raise ValueError("Invalid scores, quota or divisibility")
    free = np.ones(len(scores), dtype=bool)
    if used:
        prev = np.asarray(used, dtype=np.int64)
        if prev.min() < 0 or prev.max() >= len(scores) or len(set(used)) != len(used):
            raise ValueError("Invalid committed group IDs")
        free[prev] = False
    ids = np.flatnonzero(free)
    order = ids[np.lexsort((ids, scores[ids]))]
    raw = order[:quota].tolist()
    # Prevent singleton survivors from consuming the same quota indefinitely.
    # Keep raw for audit and rank the eligible sequence by exactly the same key.
    if divisible == 1:
        eligible = free.copy()
        for group in groups:
            start = int(group['global_start_idx'])
            end = start + int(group['num_groups'])
            members = np.flatnonzero(free[start:end]) + start
            if len(members):
                # Last maximum wins the retention tie (low IDs are removed first).
                rev = members[::-1]
                eligible[rev[np.argmax(scores[rev])]] = False
        order = order[eligible[order]]
    gap = None
    if 0 < quota < len(order):
        gap = float(scores[order[quota]] - scores[order[quota-1]]) / max(
            1e-8, float(scores[order].std(dtype=np.float64, ddof=1)))
    rank = np.full(len(scores), len(scores), dtype=np.int64)
    rank[order[:quota]] = np.arange(len(order[:quota]))
    local, accepted = {}, set()
    cursor = 0
    for group in groups:
        start, size = int(group['global_start_idx']), int(group['num_groups'])
        if start != cursor:
            raise ValueError("Non-contiguous group layout")
        cursor += size
        ranks = rank[start:cursor]
        candidates = np.flatnonzero(ranks < len(raw))
        if not len(candidates):
            continue
        available = int(free[start:cursor].sum())
        keep = max(divisible, available - len(candidates))
        keep = ((keep + divisible - 1) // divisible) * divisible
        count = max(0, available - keep)
        if count:
            chosen = candidates[np.argsort(ranks[candidates])[:count]]
            local[id(group)] = sorted(chosen.tolist())
            accepted.update((chosen + start).tolist())
    if cursor != len(scores):
        raise ValueError("Score and group counts differ")
    return Plan(quota, raw, [i for i in order[:quota].tolist() if i in accepted], local, gap, len(ids))

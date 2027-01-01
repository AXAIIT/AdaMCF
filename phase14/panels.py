"""Frozen assignments for both natural resource panels."""

configs = {
    "G21": ("G21", "shared", 536),
    "CF": ("C", "flops", 559),
    "SF": ("S", "flops", 499),
    "CP": ("C", "params", 526),
    "SP": ("S", "params", 553),
}
runs = {}
assignments = {}
for i, tag in enumerate(configs):
    for j in range(4):
        seed = (0, 1, 2, 123)[(i + j) % 4]
        arm, metric, n = configs[tag]
        key = f"{seed}_{tag}"
        runs[key] = (seed, arm, metric)
        assignments[key] = n
jobs = list(runs)

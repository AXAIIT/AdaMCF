# Phase 2 · ResNet-110 / CIFAR-100

Run phase2/run.sh with the deployed revision and seed from a new empty output directory.
The script uses four GPUs (hard, soft, uniform, randomized hard direction), with one process per GPU.
The optional third argument smoke reduces the data, changes quotas and epsilon, and cannot be used as a performance result.

The uniform rerun uses seed 42, the same pre-existing dense checkpoint in all arms and deterministic epoch batches.
Within each class of the CIFAR-100 training set, 400 examples train the backbone, 50 are used for search, 25 for held-out direction diagnostics and 25 for validation. The starting checkpoint may have seen these subsets during pretraining. The test set is separate. Checkpoint selection does not use test accuracy. No claim of statistical significance can be made from one seed.

The run has five warmup epochs without alpha updates, 100 pruning periods with cumulative rounded uniform allocation, and 100 epochs of finetuning on the physically compact network. SGD uses momentum 0.9 with cosine LR, starting at 0.01 for pruning and 0.001 for finetuning. Total target group sparsity is 0.5. Resource counts include all parameters and Conv2d/Linear MACs, one multiply-accumulate counted once. These are not timings or an exact match to THOP.

Every arm uses the same schedule. At the end of period j (one-based), exactly round(1064*j/100) groups have been removed. There are 36 periods of 10 and 64 of 11, with no final catch-up. The "uniform" arm name refers to fixed equal criterion weights. The cosine learning rate schedule is unchanged.

Hard and soft use 0 and 0.7 as the fraction retained in temporary probes. Uniform skips all alpha updates. Random multiplies each raw hard finite-difference coordinate by an independent random sign before gradient EMA. Each active step uses up to four 125-example search microbatches, growing from one. The same ten candidate plans are measured under both ratios on each paired trajectory. A disjoint rotating block of four diagnostic microbatches evaluates hard loss. None of these diagnostic labels feed the update.

Both trial steps start with the same incoming weights and EMA. The matched trials shrink the longer L1 displacement to the shorter length, leaving direction unchanged. These are local controls, not separate training trajectories. On periods 0,10,...,80 when an update is eligible, shadow copies train for one pruning period on the same SGD minibatches. Identical group sets are evaluated once. The executed trajectory must reproduce its own shadow loss within 1e-4. Only the main path continues to the next period.

Each arm records meta.json, ids.npz, epochs.jsonl, diagnostics/zo.jsonl, normalized score matrices, checkpoints/, export/, pruned.json and final.json. Hard and soft also record paired.jsonl and recovery.jsonl. The monitor writes status, monitor.log and summary.json. Paired losses are new minus old, so negative is better. Same-sign rates exclude zeros, whose counts are shown separately. Individual periods are correlated observations. Time includes diagnostic work, which differs by arm.

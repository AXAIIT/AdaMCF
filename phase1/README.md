# Phase 1 correctness checks

Run `bash phase1/run.sh "$(git rev-parse HEAD)"` in a checkout on the experiment host.
Set OTO_ROOT to the existing OTOv2 dataset/model workspace and PYTHON_BIN to a PyTorch environment if different from the defaults in run.sh.
The runner pins PYTHONPATH to the checkout, limits execution to ten minutes, and writes status, process statistics, console output and summary into a new UTC-stamped directory. It does not run a full training job.

Each scenario uses the same ResNet-110 checkpoint, four training examples and two separate pairs of CIFAR-100 training samples for probes. Four periods of three SGD steps exercise selection, state restoration, empty budgets, and layer constraints. The gap threshold is intentionally raised for coverage. Stress cases increase epsilon and quota to trigger coordinate switches. They are controls, not recommended hyperparameters.

For training, set `alpha_scheduler_cfg={"diagnostic_dir": unique_run_path}` when constructing HESSO. Give each run and process its own directory. Scores are captured per search step, including skipped steps. Keep diagnostics off for timing benchmarks. Alpha warmup uses 0.7 as in the server baseline. The production ratio defaults to 0. Set warmup_updates to zero for comparisons without warmup.

- scores/step_*.npz stores normalized per-group scores and previously selected IDs.
- zo.jsonl records config, start (including skip reason), signed candidates, coordinates, updates, errors and commit checks. Periods and IDs start at zero. Steps start at one. Batch indices refer to the supplied cache. Save sample IDs with the run metadata.
- Candidate alpha is the search point. Weights are the exact coefficients used after device normalization. Use weights for replay to avoid rounding differences near ties.
- Candidates are ranked by score then global ID after filtering committed groups. A layer must retain at least one divisible block. For unit divisibility the highest-scoring survivor per layer is excluded before allocating the quota and computing the gap. With larger divisors partial blocks remain a reported shortfall.
- A production plan mismatch aborts before committing. A null match indicates no scheduled virtual prediction. Candidate failures propagate after restoration. For a loss requiring training-mode outputs, explicitly set eval_train_mode after checking its semantics. There is no automatic retry on arbitrary loss errors.
- The summary reports applied logical selections, not physical graph compaction or final accuracy. The check does not cover every hardware backend or architecture.

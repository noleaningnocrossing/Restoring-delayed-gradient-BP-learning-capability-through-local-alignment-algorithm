# Local Delayed-BP Experiment 4

**Language:** Chinese full report in `REPORT.md`.

This is the fourth round of a study on two-branch, local-alignment training, explicitly relaying delayed supervised δ between adjacent layers. The baseline data are sklearn Digits, a dual Tanh MLP with 64-wide hidden layers, and minibatch SGD.

## Implemented methods

- `bp_task`, `bp_joint`, `local`: ordinary full task BP, full task+alignment BP, and earlier strictly local alignment.
- `delay1`: a historical mini-batch task gradient advances one layer per training tick; local alignment uses the current mini-batch.
- `event`: next-tick **full reverse sweep**, an upper-bound for propagation speed, not genuine hardware pipeline parallelism.
- `block4`, `block8`, `block16`, `block32`: advance up to K hidden layers each tick.
- `block4_snapshot`, `block8_snapshot`, etc.: historical per-layer forward weight snapshots for historical Jacobians.
- `block4_log`: low-rank SGD update logs reconstruct historical matrix-vector actions without saving full historic weight matrices. This is exact in real arithmetic; small floating errors occur in practice.

## Quick start

```bash
python -m pip install numpy pandas torch scikit-learn matplotlib
python run.py --depths 9 13 --seeds 11 22 --epochs 25 --methods bp_task bp_joint local delay1 event block4 block4_snapshot --outdir ./demo
python run.py --depths 25 --seeds 11 --epochs 25 --methods block4_log --outdir ./demo_log
python audit.py
```

`run.py` stores raw curves, final results, statistics, and a configuration JSON. For larger 49-layer runs, run methods separately to manage CPU load. `aggregate.py` assumes the recorded raw run folders included in this package.

## Reading results

- `REPORT.md`: detailed methodology and limitations.
- `summary_25ep.csv`: two-seed mean results for main methods (same 25-epoch budget).
- `all_final_25ep.csv`: seed-level results.
- `accuracy_by_depth.png`: primary graph.
- `buffer_memory.png`, `runtime_cpu.png`: buffered state and serial CPU time (not total VRAM/RSS, not real pipelining).
- `block_size_49.png`: block hop-size stress test.
- `audit.json`: autograd correctness and compressed-log vs full-snapshot numerical comparisons.

**Important:** This code performs globally-equivalent chain-rule delta propagation on historical minibatches, distributed over time. It is *not* proof of implicit error learning from local alignment alone. `event` does a full serial backward sweep in one tick. Real device parallel speedup has not been measured, and 49-hidden-layer results show failure of several configurations.

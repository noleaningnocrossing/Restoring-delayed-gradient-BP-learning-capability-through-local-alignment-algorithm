# Local delayed-BP experiment 5: learning-rate sweep

This is the reproducible fifth round of the two-branch local learning study. The full Chinese analysis is in [`REPORT.md`](REPORT.md).

## Design

- Dataset: sklearn Digits (8×8, 10 classes), stratified 75/25 split; StandardScaler fitted on train only.
- Two independent MLP branches, 49 Tanh hidden layers of width 64 each; each branch has a 10-class output.
- Minibatch 32; SGD, no momentum; **local alignment weight alpha=0**.
- Train for 25 epochs; main study uses seeds 11 and 22 and learning rates **0.01, 0.02, 0.035, 0.05, 0.075**. Seed 33 sampled at 0.02 and 0.05; 60-epoch follow-up at 0.02 (seeds 11, 22).
- All same-seed runs use the same model initialization, batch order, and data split.

Five training modes:

1. `bp_task`: normal full BP, immediate update on every layer.
2. `hidden_delay`: accurate historical BP gradient cached at forward, hidden-layer gradients applied at next minibatch; output layer updates immediately.
3. `full_delay`: accurate historical BP gradients for every layer are applied at next minibatch; current gradient is calculated **before** applying the previous one.
4. `event_current`: prior minibatch error re-propagated through all hidden layers during next tick with old activations and **current** downstream weights; output layer current update.
5. `event_snapshot`: same as `event_current` but uses original forward weight snapshots. Its parameter trajectory matches `hidden_delay` exactly (audit max error 0).

## Re-run

Install requirements: Python 3.10+, numpy, pandas, torch, scikit-learn, matplotlib.

From this directory:

```bash
python experiment.py --seeds 11 22 --lrs .01 .02 .035 .05 .075 --methods bp_task hidden_delay full_delay event_current event_snapshot --epochs 25 --outdir my_runs
```

For the aggregated report, the bundled raw results are already in `seed11/` and `seed22/`; run:

```bash
python analyze.py
python write_report.py
python gradient_diagnostics.py --lrs .02 .05 --seed 11 --epochs 8
python parameter_drift.py
```

The diagnostics run forward gradients on the **same previous minibatch** under current weights, to remove cross-minibatch differences. There are 24 diagnostic checkpoints from one seed per method and LR, so gradient error summaries should be viewed as exploratory, not generalizable statistical estimates.

## Files

- `REPORT.md`: complete Chinese paper-style analysis and caveats.
- `experiment.py`: trainer / run matrix / per-run CSV writer.
- `reference4/`: self-contained previous experiment's manual BP and local relay code, reused here.
- `gradient_diagnostics.py`, `parameter_drift.py`: independent gradient and parameter drift probes.
- `all_results.csv`, `all_curves.csv`, `summary.csv`: 50 primary runs and aggregate results.
- `all_available_results.csv`: 50 main runs plus six selective seed-33 runs.
- `long60_results.csv` and `long60_accuracy.png`: two-seed 60-epoch extension at LR=.02.
- `gradient_probe.csv`, `gradient_probe_summary.csv`, `weight_drift.csv`: mechanistic diagnostics.
- `lr_accuracy.png`, `lr_heatmap.png`, `lr_loss.png`, `gradient_diagnostics.png`: figures.

No GPU throughput or pipeline parallelism is claimed; event relay computes a serial full reverse chain on a subsequent training tick. This project uses **test accuracy for exploratory reporting**, not a separate validation set for unbiased hyperparameter optimization.

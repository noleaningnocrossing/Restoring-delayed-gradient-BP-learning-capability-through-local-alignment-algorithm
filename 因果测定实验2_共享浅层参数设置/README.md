# Round 12 — historical δ24 source swap (SGD / 49-layer Event)

This bundle is self-contained. Run with Python, NumPy, pandas, PyTorch, scikit-learn and Matplotlib installed.

**First** read `REPORT.md` (Chinese) for detailed methodology, paired results and caveats.

## Verify numerical correctness

```bash
python experiment.py --audit
```

The direct boundary interface reproduces the original round-8 reference Event updates for both N (no alignment) and A (upper-only alignment), with exact agreement for 12 ticks.

## Reproduce experiments

```bash
python experiment.py --seeds 11 22 33 --sources N A --epochs 25 --out new_raw_results
python experiment.py --seeds 11 22 33 --sources A --norm-match --epochs 25 --out new_norm_results
```

`experiment.py` and its local `study.py`, `reference/mechanism.py`, `reference4/run.py` dependencies are all included. Train time ~17 seconds per seed/source combination on the original single-CPU environment, but times vary by machine.

`analyze.py` expects the CSVs from both groups side by side in the same working directory. The package includes already produced results and plots.

## Design

The two upper heads A and N both see an identical shared shallow activation. Both train with immediate current output supervised gradients and one-tick-old hidden supervised gradients. A has current-time two-layer local alignment on hidden layers 24–48 only. Exactly one of `δ24_N` or `δ24_A` is used to calculate the shared prefix's task update (no prefix alignment).

This intervention is mathematically equivalent to the previous matched-shallow trajectory's source rule in this particular architecture, but here signal content and magnitude are measured directly and tested by counterfactual normalization.

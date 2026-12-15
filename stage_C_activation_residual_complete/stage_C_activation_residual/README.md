# Stage C reproducibility

Python environment: torch 2.10+cpu, scikit-learn, NumPy, Matplotlib. The experiments run sequentially on CPU with one thread per worker.

```bash
python experiment.py --audit
# Representative five-seed residual-GELU critical condition
python experiment.py --phase residual --activations gelu --inits xavier --depths 25 --lrs .05 --seeds 11 22 33 101 102 --delays 4 --alphas 0 1 --epochs 25 --residual --workers 4
python experiment.py --phase residual --activations gelu --inits xavier --depths 25 --lrs .05 --seeds 11 22 33 101 102 --delays 4 --alphas 0 1 --epochs 60 --residual --workers 4
python analyze.py
```

Every `runs/*.json` is atomically written. In `summary.csv`, `mean_accuracy_completed` is meaningful only for completed runs, and `mean_accuracy_last_observed` is diagnostic only. Do NOT use last observed accuracy from `nonfinite` runs as epoch-25 or epoch-60 performance.

The residual block is a minimal identity skip MLP without normalization, scaled by 1/sqrt(H); it is not a standard ResNet. Activation-only comparison includes a He-initialized non-Tanh control and a fixed-Xavier exploratory control. No actual hardware pipeline speedup was measured.

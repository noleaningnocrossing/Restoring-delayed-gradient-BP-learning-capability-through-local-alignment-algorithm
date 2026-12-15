# Round 8 — Local alignment mechanism in 49-layer delayed BP

A direct, same-run PyTorch replication and causal ablation of Round 7's Event algorithm. This study reuses the **exact** two-branch sklearn Digits model from Round 4 in `reference4/run.py`.

## Protocol

- 49 hidden layers per branch, width 64, Tanh, independent 10-class output layers.
- Train/test stratified 75/25 split, training-only input normalization; batch size 32.
- SGD LR=0.05, 25 epochs. Seeds 11, 22, 33 for major conditions.
- Historical supervision δ arrives at all hidden layers one batch after its forward; current weights compute history's Jacobian; original historical activations are used for weight gradients.
- The local alignment vector is the gradient of the current-batch adjacent two-layer alignment objective, exactly as Round 4 Event. `alpha=1` unless specified otherwise.
- Experiments use `torch.set_num_threads(1)`. Test metric is the average accuracy of the two independent branches.

## Controls

- `none`: no alignment applied; historical supervision only.
- `full`: full adjacent-layer alignment (α=1 or α=0.5).
- `parallel`: only the component of each branch/layer alignment parameter gradient **parallel to that layer's arriving historical task gradient**, weights and biases jointly.
- `orthogonal`: only the perpendicular component.
- `random_orth`: replace alignment with a fresh Gaussian random vector, projected perpendicular to historical task gradient and normalized to the same local alignment norm, independently per branch/layer/tick.
- `shallow_only`: apply alignment gradients to hidden layers 0–23, input-side.
- `deep_only`: apply alignment gradients to hidden layers 24–48, output-side.

Parallel/orthogonal controls were run for 2 seeds; the major controls for 3. An independent set of 2 seeds measures **offline** per-layer Tanh derivative, layerwise branch difference and current-task δ. Offline oracle gradients used by probes never affect updates.

## Reproduce

```bash
pip install numpy pandas matplotlib torch scikit-learn
python mechanism.py --audit
python mechanism.py --seeds 11 22 33 --alphas 1 --interventions full none shallow_only deep_only random_orth --epochs 25
python mechanism.py --seeds 11 22 33 --alphas 0.5 --interventions full --epochs 25
python mechanism.py --seeds 11 22 --alphas 1 --interventions parallel orthogonal --epochs 25 --probe
python layer_diagnostics.py --seeds 11 22 --methods none full deep_only
python analyze.py
```

**Note:** The scripts append to `curves.csv` / `probes.csv`; save or delete existing CSV before rerunning to avoid duplicate rows. `--audit` compares the original Event implementation against this study's mechanism with a *zero* stepwise parameter discrepancy for small networks. A separate 49-layer 240-step audit is provided in `audit_long.py` and `audit_long.csv`.

## Contents

- `REPORT.md`: detailed Chinese analysis and caveats.
- `mechanism.py`, `layer_diagnostics.py`, `analyze.py`, `audit_long.py`: independent source scripts.
- `reference4/run.py`: original network and Relay implementation.
- `curves.csv`: individual epoch records; `ablation_final.csv`, `ablation_summary.csv`: final results.
- `probes.csv`, `gradient_probe_summary.csv`: historical, alignment and current-oracle gradient direction/norm diagnostics.
- `layer_diagnostics.csv`: offline activation derivatives and signal RMS at each depth segment.
- `*.png`: original analysis figures.

## Cautions

1. Strong stochastic/numerical sensitivity at this 49-layer LR=0.05 setting. Stored Round 7 seed-33 output was not reproduced exactly in this runtime. In this runtime, rerunning the original Round 7 `experiment.train` at `torch.set_num_threads(1)` gave the **same results** as the new study's full/none interventions. Do not concatenate numeric results from separate archival runs as if they were paired.
2. The causal ablations do not prove a universal mechanism; only three seeds, one dataset, one loss weight and one 25-epoch horizon. The strongest mechanism evidence is the *layer-localization* and *Tanh derivative* pattern, not direct proof that alignment always fixes a stale gradient.
3. The Event computation propagates an old sample through the full hidden chain serially on the next tick; not proof of hardware throughput benefit.

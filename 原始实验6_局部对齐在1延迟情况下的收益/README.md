# Round 6 – Local alignment in stabilized delayed BP

See [Chinese scientific report](REPORT.md). Reproduce with:

```bash
python -m pip install torch scikit-learn numpy pandas matplotlib
python experiment.py --seeds 11 22 --alphas 0 .01 .03 .1 .3 1 3 --methods event_current --epochs 60 --probe
python experiment.py --seeds 33 44 --alphas 0 .1 .3 1 3 --methods event_current --epochs 60
python experiment.py --seeds 11 22 --alphas .01 1 --methods bp_joint --epochs 60
python experiment.py --seeds 11 22 --alphas 0 --methods bp_task --epochs 60
python analyze.py
python finish.py
```

Uses CPU by default. The default experiment output directory is `/mnt/data/local_learning_experiment6`; supply `--outdir .` for the local directory. The original reference implementation is bundled in `reference4/run.py`.

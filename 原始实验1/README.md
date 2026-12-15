# Local learning benchmark

Install `pip install torch scikit-learn numpy pandas matplotlib` (versions in baseline environment: Python 3.13, torch 2.10.0+cpu, sklearn 1.8.0).

Use `python benchmark.py --help`. Main run: `python benchmark.py --epochs 120 --seeds 11 22 33 --datasets digits breast_cancer --methods bp_task bp_joint local --alphas 0.1 1 3`.

The main experiment CSVs, figures and Chinese `REPORT.md` are in this folder. For convenience, the full source and data are archived in `local_learning_benchmark.zip`.

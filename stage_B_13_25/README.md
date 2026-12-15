# Stage B · Distributed Stale Gradient Delays

两深度（13、25）/ 最大延迟（0、1、2、4）/ 学习率 / 局部对齐 α=0、1 的实验。中文完整方法和结果见 `REPORT.md`。

## Reproduce

```bash
python experiment.py --audit
python experiment.py --depths 13 25 --lrs 0.02 0.05 0.075 0.10 --seeds 11 22 33 101 102 --delays 1 2 4 --alphas 0 1 --epochs 25 --workers 4
python experiment.py --depths 13 --lrs 0.15 0.20 0.25 --seeds 11 22 33 101 102 --delays 1 2 4 --alphas 0 1 --epochs 25 --workers 4
python snapshot_control.py --depths 25 --lrs 0.05 0.10 --seeds 11 22 33 101 102 --delays 4 --alphas 0 1 --epochs 25 --workers 4
python experiment.py --depths 25 --lrs 0.10 --seeds 11 22 33 101 102 --delays 4 --alphas 0 1 --epochs 60 --workers 4 --out ./long60
python summarize.py
python make_additional.py
```

`experiment.py` 优先从压缩包内的 `reference4/run.py` 和 `reference7/experiment.py` 载入原始网络、数据处理与 `MixedRelay`。两份文件分别是第四轮和第七轮代码的原始副本。压缩包自包含，无需之前实验目录。

Run files are saved immediately and atomically after each configuration. Original run outputs contain the complete recorded checkpoints, not reconstructed from rounded standard output. No real parallel training throughput is claimed.

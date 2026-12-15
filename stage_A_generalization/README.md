# 阶段 A 一步延迟 + 局部对齐普遍性实验

2026-12-02 使用 Conda `future_version` 环境进行了完整复跑。新输出和复跑说明位于 [`rerun_20261202`](rerun_20261202/README.md)。本目录原有 CSV、日志、图表和 `REPORT.md` 保留为旧实验记录；新旧记录不可混合统计。

请先阅读 `REPORT.md` 查看测量定义、真实完成范围和限制。`verified_results.csv` 是核对 172 条训练轨迹的主要数据入口；`source=log_rounded` 表示从运行日志保留的三位小数准确率恢复，不能用该行来统计缺失的训练损失。

重现实验（需要 PyTorch、NumPy、pandas、scikit-learn）：

```bash
python stage_a.py --seeds 11 22 33 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 --lrs .05 --epochs 25 --workers 4
python stage_a.py --seeds 11 22 33 101 102 --lrs .01 .02 .035 .075 --epochs 25 --workers 4
python stage_a.py --seeds 11 22 --lrs .02 .05 --alphas 0 1 --epochs 60 --workers 4
```

以上调用要求当前目录设置为本报告所在目录。执行会向当前 `results.csv` / `curves.csv` 添加未存在的记录；若希望完全独立复跑，请为每条命令加上 `--outdir` 指向同一个空白目录。

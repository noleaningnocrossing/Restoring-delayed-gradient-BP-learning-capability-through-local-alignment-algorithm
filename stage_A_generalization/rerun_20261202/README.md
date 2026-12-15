# 阶段 A 完整复跑（2026-12-02）

本目录保存使用 Conda `future_version` 环境重新执行 `stage_a.py` 得到的独立结果。旧实验的 172 条最终记录中，50 条仅从三位小数日志恢复，训练损失和学习曲线不完整。本次按原实验配置重新训练全部 172 条，不与旧 CSV 混合。

## 环境

- Windows 10（构建 26200）；Python 3.10.20
- PyTorch 2.10.0、NumPy 2.2.6、pandas 2.3.3、scikit-learn 1.7.2、Matplotlib 3.10.9
- 运行解释器：`C:\Users\deuse\miniconda3\envs\future_version\python.exe`

## 复跑命令

从上一级目录运行。`stage_a.py` 会跳过输出目录中 `results.csv` 已有的配置；完整独立复跑需指定新的空目录。

```powershell
& C:\Users\deuse\miniconda3\envs\future_version\python.exe stage_a.py --seeds 11 22 33 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 --lrs .05 --epochs 25 --workers 4 --outdir rerun_20261202
& C:\Users\deuse\miniconda3\envs\future_version\python.exe stage_a.py --seeds 11 22 33 101 102 --lrs .01 .02 .035 .075 --epochs 25 --workers 4 --outdir rerun_20261202
& C:\Users\deuse\miniconda3\envs\future_version\python.exe stage_a.py --seeds 11 22 --lrs .02 .05 --alphas 0 1 --epochs 60 --workers 4 --outdir rerun_20261202
& C:\Users\deuse\miniconda3\Scripts\conda.exe run -n future_version python make_rerun_report.py --outdir rerun_20261202
```

绘图需要 Conda 激活时提供的动态库路径，因此汇总命令使用 `conda run`。直接调用环境中的 Python 可以完成训练，但在本机绘图时发生了本机库错误。

## 完整性与主要结果

校验通过：25 轮 160 条、60 轮 12 条，共 172 条完整最终记录；`curves.csv` 有 1056 行。每条记录的 `reason=complete` 且达到预定轮数。`verified_results.csv` 的 172 条均为 `source=rerun_full`，没有日志补值。同一环境重复执行种子 11、学习率 0.05、Event α=0 的 25 轮任务，最终准确率与测试损失均和保存值完全一致。

25 轮平均测试准确率：

| 学习率 | 种子数 | BP | Event α=0 | Event α=0.3 | Event α=1 |
|---:|---:|---:|---:|---:|---:|
| 0.010 | 5 | 86.6% | 84.2% | 85.5% | 84.8% |
| 0.020 | 5 | 90.8% | 81.5% | 83.2% | 88.7% |
| 0.035 | 5 | 88.8% | 63.7% | 78.6% | 84.0% |
| 0.050 | 20 | 86.7% | 42.2% | 68.7% | 67.8% |
| 0.075 | 5 | 55.1% | 21.3% | 38.5% | 61.2% |

学习率 0.05 的 20 组配对种子中，α=0.3 相对 α=0 的平均增益为 **26.52 个百分点**，bootstrap 95% 区间为 `[18.91, 33.86]`；α=1 的平均增益为 **25.67 个百分点**，区间为 `[16.07, 35.43]`。提升超过 5 个百分点的种子分别为 16/20、15/20；退化超过 5 个百分点的种子分别为 1/20、3/20。依照旧报告的严格阈值 `BP≥85%`、`BP−Event0≥15 个百分点`、`BP−Event 对齐≤5 个百分点`，符合前两个条件的有 15 组，其中 α=0.3 恢复 2 组，α=1 恢复 1 组。

60 轮补测的最终测试准确率：

| 学习率 | 种子 | BP | Event α=0 | Event α=1 |
|---:|---:|---:|---:|---:|
| 0.02 | 11 | 92.56% | 93.11% | 93.22% |
| 0.02 | 22 | 92.89% | 92.78% | 91.22% |
| 0.05 | 11 | 94.89% | 63.00% | 94.78% |
| 0.05 | 22 | 94.33% | 23.89% | 45.22% |

总体上，局部对齐在 0.05 下提高了平均准确率，但按严格恢复阈值成功的配对仍少，且 60 轮结果因种子而异。学习率 0.075 下 BP 自身的均值只有 55.1%，不能据此判断“BP 正常学习而 Event 失败”的恢复能力。

## 与旧运行的关系

按同一配置比较 172 条最终准确率，仅 20 条在 `1e-6` 容差内相同，77 条相差超过 5 个百分点。本次与旧运行的数值差异原因尚未定位；这类深层网络的训练轨迹可能对数值环境敏感，但不能据此认定具体原因。旧 `REPORT.md` 的表格和阈值计数只描述旧运行；本说明与本目录 CSV、图表共同描述本次 `future_version` 复跑。

## 文件

- `results.csv`：全部训练的最终指标，包括完整精度损失值。
- `curves.csv`：各指定轮次的训练和测试曲线。
- `verified_results.csv`、`summary.csv`、`paired_bootstrap.csv`、`long60_summary.csv`：验证后的结果及统计汇总。
- 三张 PNG：配对增益、五种子学习率扫描和成功率热图。

本目录的汇总只使用本次完整 CSV。

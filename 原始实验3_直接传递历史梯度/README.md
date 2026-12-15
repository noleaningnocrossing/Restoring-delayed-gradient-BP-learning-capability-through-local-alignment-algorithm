# 第三轮实验：逐层延迟传递历史 δ

该实验在 `sklearn` 的 Digits 手写数字数据集上，比较普通 BP、纯局部训练、直接传递历史任务梯度的延迟局部训练。网络为双分支、64 宽度、多隐藏层的 Tanh MLP；两条分支分别接受分类交叉熵监督，隐藏层可带双分支平方对齐损失。更新采用普通 SGD。

## 运行方式

需要 Python、PyTorch、NumPy、Pandas、scikit-learn 和 Matplotlib。

```bash
python run.py --epochs 120 --depths 3 5 7 9 --seeds 11 22 33 --methods bp_task bp_joint local delay_task delay_joint --outdir results
python audit.py
EXPERIMENT_DIR=results python plots.py
```

在 Windows 上可用临时修改 `plots.py` 中的 `out` 路径代替 `EXPERIMENT_DIR=...` 环境变量。`run.py` 每个条件运行后写出 `curves.csv`、`final.csv`、`summary.csv` 和 `relay_stats.json`。

延迟扩展：

```bash
python run.py --epochs 120 --depths 11 13 --seeds 11 22 --methods bp_task local delay_joint --outdir results_deep
python run.py --epochs 120 --depths 9 --seeds 11 22 --methods delay_joint delay_snapshot --outdir results_version
python hop_ablation.py --depth 9 --seeds 11 22 --hops 1 2 4 8 --outdir results_hops
```

## 方法定义

* `bp_task`: 全局 BP，仅使用两分支最终分类交叉熵；
* `bp_joint`: 全局 BP，使用最终分类和全部中间对齐损失；
* `local`: 原始方法，各隐藏层使用本层及下一层损失，最靠近输出层也使用当前最终分类监督；
* `delay_task`: 当前 mini-batch 产生输出层监督梯度后，每个训练步只向前一层传递历史 `δ`，不使用隐藏对齐；
* `delay_joint`: `delay_task` + 当前 mini-batch 的本层及下一隐藏层对齐梯度；
* `delay_snapshot`: `delay_joint`，但计算历史传播时使用对应原始前向时的邻接权重快照，而不是当前权重。

**关键实现：** 每层保存尚未收到历史梯度的 mini-batch 输入激活和 Tanh 输出激活。来自深层的 `δ` 通过正确匹配的旧激活生成本层的 task 参数梯度，再发给上一层。当前 mini-batch 的激活只负责当下局部对齐，因此不进行跨样本梯度混合。该方案不按数据集样本 ID 缓存和等待，每个时间步传输一层；但有 FIFO 及历史激活缓存，且在数学上属于分布式延迟 BP，而不是完全消除 BP。

## 重要限制

- 所有实验在 CPU 上顺序模拟各层，不是实测并行硬件性能或显存收益。CPU Python 实现中延迟版可能更慢。
- 所有历史激活是对应旧样本的，但 `delay_task/delay_joint` 默认使用最新相邻权重传播，存在参数版本误差；`delay_snapshot` 专门诊断该因素。
- 尽管输出梯度按时间分散传播，每个训练样本的监督信息仍最终经过各个隐藏层，计算量不等于自动小于普通 BP。
- 此结果仅限小型 Digits 数据集、Tanh MLP、SGD 和少量随机初始化；不能当作一般收敛证明。

## 其他图形与分析

`extra_plots.py` 合并主试验和 11/13 层扩展；`version_delay_plot.py` 将长延迟时使用当前权重和历史参数快照的测试准确率放在同一张图。对应 CSV 是 `hop_summary.csv`、`depth_extended_summary.csv` 和 `version_delay_summary.csv`。

**主要新发现：** 9 层每层等待 32 个 batch 时，使用当前相邻层权重的版本只有 23.89%（2 种子平均）；采用与原样本前向对应的历史权重快照后恢复到 91.33%。因此大延迟导致的最大退化主要与历史激活/当前权重版本混合有关，不能只归因于表示坍缩或传输延迟本身。详见 `REPORT.md`。

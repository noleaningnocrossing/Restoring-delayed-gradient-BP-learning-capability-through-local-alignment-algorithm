# 局部时间创新补偿：第二次实验

首先阅读 [`REPORT.md`](REPORT.md)。核心源码是 [`run.py`](run.py)：可从命令行复现原始局部训练、标准 BP、未补偿时间创新、经过 Gram 逆补偿的时间创新，以及历史缓存错配消融。

主要结果：`summary.csv`、`main/curves.csv`、`main/final.csv`、`depth9/curves.csv`、`depth9_long/curves.csv`、`ablations.csv`。核心图：`depth_accuracy.png`、`depth_scaling.png`、`depth9_stress.png`、`accuracy_depth_3.png`、`accuracy_depth_5.png`、`accuracy_depth_7.png`、`variance_depth_3.png`、`variance_depth_5.png`、`variance_depth_7.png`。

## 注意事项

1. `innovation_comp` 是**新增的样本级缓存/局部反演/延迟传递训练算法**，不只是把原始 `local` 的梯度乘上一个系数。
2. 它不是严格的异步硬件流水线实现；也没有通过本实验论证与 BP 不同的理论优势。
3. 本实现采用普通 SGD 便于从参数更新残差中解释创新量；使用 Adam/动量时不可直接套用同一反演式。
4. 请勿将此原型的 CPU 时间用作潜在硬件并行性能指标。

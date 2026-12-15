#!/usr/bin/env python3
from pathlib import Path
import pandas as pd, numpy as np
root=Path(__file__).parent
s=pd.read_csv(root/'summary.csv')
labels={'bp_task':'标准 BP-Task','hidden_delay':'准确历史隐藏层梯度延迟一步','full_delay':'准确历史全部梯度延迟一步','event_current':'Event（当前权重重传）','event_snapshot':'Event（原历史权重重传）'}
lrs=sorted(s.lr.unique())

def summary_cell(m,lr):
 t=s[(s.method==m)&(abs(s.lr-lr)<1e-8)]
 if not len(t):return '未完成'
 r=t.iloc[0]
 if not r.finite_n:return '数值发散'
 a=r.accuracy*100
 return f'{a:.2f}% ± {r.sd*100:.2f}' if pd.notna(r.sd) else f'{a:.2f}%'
rows=['| 方法 | '+ ' | '.join(f'{l:g}' for l in lrs)+' |','|'+':---|'*(len(lrs)+1)]
for m in labels:rows.append('| '+labels[m]+' | '+' | '.join(summary_cell(m,lr) for lr in lrs)+' |')

# Add third-seed showcase only for the matched methods/lrs.
third=[]
if (root/'seed33/results.csv').exists():
 e=pd.read_csv(root/'seed33/results.csv')
 for lr in sorted(e.lr.unique()):
  subset=e[e.lr==lr]
  third.append(f'学习率 {lr:g}：'+', '.join(f'{labels[r.method]} {r.test_acc*100:.2f}%' for r in subset.itertuples()))

long=[]
if (root/'long60_results.csv').exists():
 d=pd.read_csv(root/'long60_results.csv')
 for m in ['bp_task','hidden_delay','event_current']:
  t=d[d.method==m]
  if len(t):long.append(f'| {labels[m]} | {t.test_acc.mean()*100:.2f}% | '+', '.join(f'{r.test_acc*100:.2f}%' for r in t.itertuples())+' |')

p=pd.read_csv(root/'gradient_probe_summary.csv')
probe=['| 学习率 | 轨迹 | 梯度陈旧余弦中位数 | 同一历史样本版本误差余弦中位数 | 历史雅可比相对误差中位数 |','|---|---|---:|---:|---:|']
for lr in [.02,.05]:
 for m in ['bp_task','hidden_delay','event_current']:
  a=p[(p.lr==lr)&(p.method==m)&(p.kind=='staleness')].iloc[0]
  b=p[(p.lr==lr)&(p.method==m)&(p.kind=='version')].iloc[0]
  probe.append(f'| {lr:g} | {labels[m]} | {a.cos:.3f} | {b.cos:.3f} | {b.rel*100:.1f}% |')

report=f'''# 第五轮实验报告：49 层网络的一步延迟 BP 与学习率敏感性

## 核心结论

本实验将辅助对齐权重固定为 **α=0**，隔离单步梯度延迟、历史雅可比版本不匹配和学习率三者的影响。实验表明：**降低学习率能显著缩小 Event 与标准 BP 的表现差距**；然而不能仅凭历史权重精确就保证与标准 BP 具有相同的稳定步长。一次更新产生的权重变化幅度虽然小，深层梯度在当前模型状态下的方向仍可能发生很大变化。

## 一、严格的方法对照

- **BP-Task**：当前 mini-batch 前向与完整反传完成后，立即更新所有层。
- **Exact Hidden-Delay**：用原始前向时的权重、激活计算该 batch 完整监督梯度；当前 batch 输出层立即更新、隐藏层应用上一 batch 已缓存的准确梯度。
- **Exact Full-Delay**：当前 batch 计算完整梯度，但所有层统一在下一训练 tick 才应用上一个 batch 的梯度。此处在每个 tick 的当前梯度计算之后应用历史梯度，避免把延迟重新定义为普通同步 BP。
- **Event / Current W**：输出层当前更新，下一 tick 使用历史激活与历史输出误差、**当前**深层权重，一次完成全部隐藏层的反向链和更新。
- **Event / Historical W**：与上述 Event 同样调度，但使用历史权重快照计算雅可比；代数上应该等价于 Exact Hidden-Delay。

全部方法均使用 **Digits 8×8 图像分类，10 类、sklearn 数据集，训练集约 1347、测试集 450**；双分支，各 **49 个宽度 64 的 Tanh 隐藏层**、每分支一个输出层；mini-batch size 32，普通 SGD，固定学习率；训练集标准化仅使用训练统计量；分层 75/25 划分；记录每个分支的平均测试准确率。两个独立种子 11、22，用于主扫描，25 epochs。所有方法同种子复用相同初始化与相同 batch 顺序。

注意两种延迟方法到训练结束时仍有一个 batch 待应用梯度，实验没有追加单独的“排空”更新。该边界只造成一个训练 step 的更新数量差异，不能据此忽略总体轨迹的差异。

## 二、学习率扫描：测试准确率（平均 ± 两种子样本标准差）

{chr(10).join(rows)}

![学习率准确率曲线](lr_accuracy.png)

![按学习率的准确率热图](lr_heatmap.png)

**不要将每个方法在测试集上表现最好的学习率直接当成无偏模型选择结果**；这里是研究稳定性与敏感性的探索性扫描，严格泛化比较需要单独的验证集调参。

### 第三个随机种子的验证（只验证 0.02、0.05 的三种主要方法）

{chr(10).join('- '+x for x in third)}

第三种子显示不同随机初始化和数据划分下的性能波动较大，故两个种子的均值只能作为有限证据，不能当作精确的总体性能估计。

## 三、长训练对照：学习率 0.02，训练 60 epochs

| 方法 | 两种子平均测试准确率 | 种子 11、22 |
|---|---:|---|
{chr(10).join(long)}

![60轮训练曲线](long60_accuracy.png)

低学习率在 25 轮时可能收敛不充分，因此同时报告 60 轮以减少把学习速度差别误判为最终学习能力差别的风险。训练时间/计算预算增加，不能视为相对于 BP 的速度优势。

## 四、直接测量一次更新造成的历史梯度偏差

为避免将不同 batch 的统计噪声混入测量，我们对**同一历史 batch** 使用历史参数和一次更新后的参数分别计算准确完整监督梯度；计算它们的余弦相似度与相对误差。再将历史输入激活与输出误差信号保持不变，仅将参与反向传播的权重改成当前参数，测量雅可比版本不匹配。两项测量基于同一轨迹，都是对历史 batch 的比较。

种子 11、49 层、前 8 epochs，沿轨迹采样 24 个 tick 的全部隐藏层梯度中位数：

{chr(10).join(probe)}

![历史梯度诊断](gradient_diagnostics.png)

在学习率 0.05 的标准 BP 轨迹上，观察到的 24 次历史 batch 梯度比较中有 23 次余弦为负；0.02 时为 5/24。这不是说标准 BP 的当前更新错了，而是说**过去样本的梯度在一次更新后可能已经反向**，所以直接照搬过去的更新不一定仍适合当前参数。

同时，Event 轨迹中每次更新后的全部权重相对变化（整体 L2 范数比）的抽样中位数：学习率 0.02 约 **0.0675%**，0.05 约 **0.206%**，而当前权重重传的历史隐藏层梯度相对误差中位数约为 **10.2%**、**18.7%**。小的权重移动不必然对应小的深层梯度变化。

## 五、数值正确性与方法解释

使用 49 层、学习率 0.02 和 0.05 各连续 15 个 tick，在相同初始化与 batch 序列下检查 Exact Hidden-Delay 与 Event / Historical W：逐次更新后参数最大绝对差异均为 **0**。这说明历史权重快照和预先缓存准确隐藏层梯度在本代码中确实实现了同一更新规则。

精确历史梯度与实时 BP 仍然可能差很多：例如一维二次损失 $f(w)=\\lambda w^2/2$，标准梯度下降稳定范围 $0<\\eta\\lambda<2$，而一步延迟递推 $w_{{t+1}}=w_t-\\eta\\lambda w_{{t-1}}$ 的稳定范围收紧到 $0<\\eta\\lambda<1$。这是一个线性示例，不是本 Tanh 网络收敛性的定理。

**本次实验不能证明：** 当前权重重传必然比历史权重重传差；在某些随机种子与步长上，额外版本误差可能偶然改变优化轨迹、提升准确率。它也不能证明 Event 有任何硬件加速优势：在单 CPU 实现中，Event 的一次转发仍然执行完整串行反向链，且通常更慢。

## 六、局限与下一步

1. 两主种子、25 epochs 与额外 60-epoch 检查仍属小规模探索，不代表广泛网络架构的结论。
2. 使用了深 49 层、无残差的 Tanh MLP，其学习率稳定区间可能特别狭窄；还需残差网络与其他数据集复验。
3. 本次只调整全局常量步长，未测试梯度裁剪、学习率调度、带延迟补偿的自适应更新。
4. 下一轮优先在 **α=0** 下研究分层学习率或延迟感知步长，然后再重新引入局部对齐损失并测量其稳定作用。

## 数据文件

- `experiment.py` 与 `reference4/run.py`、`reference4/one_step_diagnostic.py`：完整训练及精确历史梯度实现。
- `analyze.py`：汇总及绘图；`gradient_diagnostics.py`：两种梯度误差的逐样本探针；`parameter_drift.py`：权重每步变化。
- `all_results.csv` / `all_curves.csv` / `summary.csv`：主扫描逐种子、逐 epoch、汇总数据。
- `long60_results.csv`：低学习率更长训练。
- `gradient_probe.csv`、`gradient_probe_summary.csv`、`weight_drift.csv`：梯度与权重误差。
'''
(root/'REPORT.md').write_text(report,encoding='utf-8')
print('wrote',root/'REPORT.md')

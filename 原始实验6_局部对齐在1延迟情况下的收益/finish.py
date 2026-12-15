#!/usr/bin/env python3
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from zipfile import ZipFile,ZIP_DEFLATED
O=Path(__file__).resolve().parent
f=pd.read_csv(O/'results.csv');c=pd.read_csv(O/'curves.csv');s=pd.read_csv(O/'summary.csv');
e=f[f.method=='event_current'];common=[0,.1,.3,1,3]
base=e[e.alpha==0].set_index('seed')
paired=[]
for a in common:
 q=e[e.alpha==a].set_index('seed')
 for seed in sorted(set(q.index)&set(base.index)):
  paired.append(dict(seed=seed,alpha=a,test_acc=q.loc[seed,'test_acc'],baseline_acc=base.loc[seed,'test_acc'],gain_pp=100*(q.loc[seed,'test_acc']-base.loc[seed,'test_acc']),test_ce=q.loc[seed,'test_ce'],baseline_ce=base.loc[seed,'test_ce']))
pd.DataFrame(paired).to_csv(O/'paired_effects.csv',index=False)
fig,ax=plt.subplots(figsize=(8.6,4.7))
for seed in sorted(base.index):
 q=[r for r in paired if r['seed']==seed]
 ax.plot([v['alpha'] for v in q],[v['gain_pp'] for v in q],marker='o',label=f'Seed {seed}',alpha=.75)
mean=pd.DataFrame(paired).groupby('alpha').gain_pp.mean()
ax.plot(mean.index,mean.values,marker='s',linewidth=2.8,label='Mean paired difference')
ax.axhline(0,linestyle='--',linewidth=1,color='black',alpha=.7)
ax.set_xticks(common);ax.set_xticklabels([str(v) for v in common]);ax.set_xlabel('Local alignment alpha')
ax.set_ylabel('Change in test accuracy vs alpha=0 (percentage points)')
ax.legend(fontsize=8,ncol=3);ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(O/'paired_effects.png',dpi=170);plt.close(fig)
# Last 3 evaluation records, paired seeds, sensitivity to endpoint.
e3=c[(c.method=='event_current')&(c.epoch.isin([40,50,60]))&(c.alpha.isin(common))]
check=e3.groupby(['alpha','seed']).test_acc.mean().reset_index()
check.groupby('alpha').test_acc.agg(['mean','std','count']).to_csv(O/'late_stage_summary.csv')
# Prepare report
fmt=lambda val: f'{val*100:.2f}%'
report='''# 第六轮实验：稳定延迟 BP 中的局部对齐误差

## 研究目标

在第五轮已找到的稳定区域（49 层 Tanh 双分支网络、SGD 学习率 0.02、60 epochs）直接重新引入相邻层局部对齐，而不是继续研究学习率调度或梯度裁剪。

**本轮结果：适当的局部对齐能够改善某些种子的测试性能，但强度与性能关系非单调；最终性能对训练阶段和随机种子敏感。**

## 可复现设置

- 数据集：sklearn load_digits，1797 个 8×8 数字图像，按各 seed 分层 75%/25% 划分训练集和测试集，StandardScaler 仅在训练集拟合。
- 网络：两个独立的分支，输入维度 64，49 个宽度为 64 的 Tanh 隐藏层，十分类输出层；分类准确率为两条分支的平均值。
- 优化：普通 SGD，学习率 0.02，batch size 32，60 epochs；所有方法使用相同 seed 下的初始化、样本次序及拆分。
- Event：输出层监督梯度立即更新；隐藏层使用上一个 batch 保存的激活与输出误差、**当前权重**逐层计算历史任务梯度，在下一训练时间步应用。每层同时接收当下 batch 的本层及下一层局部对齐损失梯度。
- 实现来源：`experiment.py` 直接调用 `reference4/run.py` 的原始 `Relay` 与 `baseline_step`，确保 α=0 与第五轮的 Event 一致。
- α 扫描：0, 0.01, 0.03, 0.1, 0.3, 1, 3。α=0.01, 0.03 仅种子 11、22；α=0, 0.1, 0.3, 1, 3 使用种子 11、22、33、44。
- 额外对照：标准 BP-Task (α=0) 和 BP-Joint (α=0.01,1)，均仅两种子 11、22；BP-Joint 的对齐损失参与**全局**反向传播，故与 Event 的局部对齐不是相同的目标梯度。
- 时间：顺序 CPU 单进程模拟；没有实现跨层的并行调度，不应将本轮当作加速实验。

## 算法目标与数学差异

对于隐藏层 i，Event 的参数增量可表示为

\[\\Delta W_{i,t}=-\\eta\\left(\\widetilde g^{\\mathrm{task}}_{i,t-1}+\\alpha\\,g^{\\mathrm{align-local}}_{i,t}\\right).\]

前一个梯度来自历史 batch，并用当前深层权重近似历史雅可比（历史激活正确匹配）。后一个梯度来自**当前 batch**，只涉及本层对齐及下一层对齐，不是对全部对齐损失作全局 BP。由于两个梯度的样本不同，不应认为它们是单一当前 batch 总损失的真实全梯度。

## 四种子主结果（epoch 60）

| α | 平均测试准确率 | 样本标准差 | 训练交叉熵 | 测试交叉熵 | 末层隐藏表征方差 | 末层对齐 MSE |
|---:|---:|---:|---:|---:|---:|---:|
'''
for alpha in common:
 row=s[(s.method=='event_current')&(np.isclose(s.alpha,alpha))].iloc[0]
 report+=f"| {alpha:g} | {row.acc_mean*100:.2f}% | {row.acc_sd*100:.2f} pp | {row.train_ce:.3f} | {row.test_ce:.3f} | {row.last_var:.3f} | {row.last_align:.3f} |\n"
report+='''

### 配对改善幅度

- α=0.3：平均 +1.14 个百分点（四种子配对标准差 2.18 pp），种子 11、22、33 改善，44 退步。
- α=1：平均 +1.36 个百分点（配对标准差 2.44 pp），前三个种子改善，44 退步。
- α=0.1：平均 -0.94 个百分点；α=3：平均 -1.28 个百分点，但 α=3 在种子 44 上单次下降约 12.22 pp，导致较大方差。
- α=0.01 和 0.03 只有两个种子（见 `summary.csv`），不能和四种子结果混合估计总体均值。

### 训练轨迹不是单调的

即使在一个固定配置内，分类准确率在第 40、50、60 轮之间仍可能强烈波动。仅对这三次测试检查点求平均：

| α | 第 40/50/60 轮准确率平均（四种子） |
|---:|---:|
'''
for a in common:
 m=check[check.alpha==a].test_acc.mean()
 report+=f'| {a:g} | {m*100:.2f}% |\n'
report+='''

这种稳健性检查使 α=0.3 的优势缩小，并且 α=1 在检查点平均下不如 α=0。不能仅凭第 60 轮的最佳性能宣称局部对齐稳定提高训练能力，也不能根据这小规模试验确定最优 α。

## 与标准 BP 的区别

在种子 11/22 的 60 轮预算下：

| 方法 | 平均测试准确率 |
|---|---:|
'''
for method,alpha,label in [('bp_task',0,'BP-Task'),('bp_joint',.01,'BP-Joint α=0.01'),('bp_joint',1,'BP-Joint α=1'),('event_current',0,'Event α=0'),('event_current',1,'Event α=1')]:
 q=f[(f.method==method)&(np.isclose(f.alpha,alpha))&f.seed.isin([11,22])]
 report+=f'| {label} | {q.test_acc.mean()*100:.2f}% |\n'
report+='''

BP-Joint α=1 明显低于 Event α=1；但二者**不能被视为优化同一个目标**，因为前者会使所有下游对齐损失对上游权重产生梯度，后者仅限制于本层及相邻下一层。对比只用于揭示对齐约束传播范围的重要性。

## 局部对齐的动态作用（谨慎解释）

随着 α 增强，两个分支末层隐藏对齐误差下降；但末层样本间方差也下降。这一现象本身不等于表示坍缩：比如 α=0.3，末层方差仍约 0.312，且训练准确率平均接近 100%。

离线梯度探针（种子 11/22，第 20 轮，固定 64 个训练样本）发现对齐梯度与同 batch 的完整任务梯度在许多层近似正交，较强 α 时深层甚至呈负余弦：

| α | 深层任务/对齐梯度余弦（均值） | 深层对齐梯度范数 / 任务梯度范数 |
|---:|---:|---:|
'''
p=pd.read_csv(O/'probes.csv');q=p[(p.method=='event_current')&(p.epoch==20)]
for a in [.03,.1,.3,1,3]:
 w=q[np.isclose(q.alpha,a)]
 if not len(w):continue
 report+=f'| {a:g} | {w.cos_deep14.mean():+.3f} | {w.ratio_deep14.mean():.3f} |\n'
report+='''

注意：该探针使用当前样本的完整 BP 任务梯度作为参考，**不是**训练中收到的延迟历史任务梯度；它只用来检测两个目标的方向关系，不能直接证明哪些项导致测试准确率上升。

## 可靠结论与限制

1. **正面结果**：在一个已经稳定的延迟 BP 区域，Event + 适中局部对齐能维持或略提升 49 层 Digits 分类的终点准确率；四个种子下 α=0.3 的平均提升约 1.14 pp，α=1 的平均提升约 1.36 pp。
2. **非单调**：α=0.1 和 3 的终点均值反而低于 α=0；后者在种子 44 上显著退化。局部对齐不能简单理解为越强越好。
3. **收敛与稳定尚未证明**：即使 α=1 在第 60 轮较好，若对第 40/50/60 轮平均，其性能弱于 α=0。不同随机种子方差大，4 个种子不足以确认稳定泛化收益。
4. **与 BP-Joint 非同目标**：BP 的全部对齐损失全链路反向传播，而 Event 对齐项只影响相邻层，不能用此比较断言 Event 数学上优于优化相同目标的 BP。
5. **机制未分离**：局部对齐对收敛速度、表示多样性、梯度方向和泛化的作用仍耦合。当前数据支持它是一个有效的候选调控信号，但尚未确定其具体因果机制。
6. **没有证明效率优势**：顺序 CPU 原型中 Event 比 BP 运行慢，研究仍聚焦通信/时间解耦可行性。

## 下一步，基于这轮结果的更直接问题

相比继续微调学习率，下一步更接近研究目标的实验是：固定学习率与深度，**分开控制局部对齐施加的位置、时间和传播范围**。例如只对浅层、只对深层、仅在监督信号到达前施加局部对齐，或对比同步的相邻层局部对齐与延迟的监督梯度。这样有望区分对齐究竟在协调表示，还是在缓解时间不一致造成的优化不稳定。

## 文件说明

`reference4/run.py`：第四轮原始模型及 Relay；`experiment.py`：第六轮训练/离线梯度探针；`analyze.py` 和 `finish.py`：结果聚合与绘图。`results.csv` 为逐种子结果，`curves.csv` 为训练轨迹，`probes.csv` 为离线梯度检查，`summary.csv` 为均值统计，`paired_effects.csv` 为逐种子配对增益。`alpha_accuracy.png`、`paired_effects.png`、`learning_curves.png`、`representation_diagnostics.png`、`gradient_alignment_probe.png` 为绘图文件。
'''
(O/'REPORT.md').write_text(report,encoding='utf-8')
(O/'README.md').write_text('''# Round 6 – Local alignment in stabilized delayed BP\n\nSee [Chinese scientific report](REPORT.md). Reproduce with:\n\n```bash\npython -m pip install torch scikit-learn numpy pandas matplotlib\npython experiment.py --seeds 11 22 --alphas 0 .01 .03 .1 .3 1 3 --methods event_current --epochs 60 --probe\npython experiment.py --seeds 33 44 --alphas 0 .1 .3 1 3 --methods event_current --epochs 60\npython experiment.py --seeds 11 22 --alphas .01 1 --methods bp_joint --epochs 60\npython experiment.py --seeds 11 22 --alphas 0 --methods bp_task --epochs 60\npython analyze.py\npython finish.py\n```\n\nUses CPU by default. The default experiment output directory is `/mnt/data/local_learning_experiment6`; supply `--outdir .` for the local directory. The original reference implementation is bundled in `reference4/run.py`.\n''',encoding='utf-8')
zip_path=O.parent/'local_learning_experiment6_full.zip'
keep=['README.md','REPORT.md','experiment.py','analyze.py','finish.py','reference4/run.py','results.csv','curves.csv','probes.csv','summary.csv','paired_effects.csv','late_stage_summary.csv','alpha_accuracy.png','paired_effects.png','learning_curves.png','representation_diagnostics.png','gradient_alignment_probe.png']
with ZipFile(zip_path,'w',compression=ZIP_DEFLATED,compresslevel=7) as z:
 for k in keep:z.write(O/k,arcname=k)
with ZipFile(zip_path) as z:
 assert z.testzip() is None
 print('Created',zip_path,'bytes',zip_path.stat().st_size,'files',len(z.namelist()))

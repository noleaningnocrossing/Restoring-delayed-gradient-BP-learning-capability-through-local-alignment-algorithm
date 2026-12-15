import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
base=Path('/mnt/data/local_learning_experiment')
files=sorted(base.glob('digits_*/all_curves.csv'))+sorted(base.glob('breast_*/all_curves.csv'))
df=pd.concat([pd.read_csv(p) for p in files],ignore_index=True) if files else pd.read_csv(base/'all_curves.csv')
df.to_csv(base/'all_curves.csv', index=False)
finals=df[df.epoch==120].copy()
finals.to_csv(base/'final_runs.csv',index=False)
grp=finals.groupby(['dataset','mode','alpha'],as_index=False).agg(
  test_acc_mean=('test_acc','mean'),test_acc_std=('test_acc','std'),
  task_loss_mean=('test_task_loss','mean'), task_loss_std=('test_task_loss','std'),
  train_acc_mean=('train_acc','mean'),
  hidden_var1_mean=('variance_1','mean'), hidden_var2_mean=('variance_2','mean'),hidden_var3_mean=('variance_3','mean'),
  hidden_power1_mean=('power_1','mean'),hidden_power2_mean=('power_2','mean'),hidden_power3_mean=('power_3','mean'),
  align1_mean=('align_1','mean'), align2_mean=('align_2','mean'),align3_mean=('align_3','mean'),
  seconds_mean=('wall_seconds','mean'))
grp.to_csv(base/'summary.csv',index=False)
print(grp.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
for ds in ['digits','breast_cancer']:
    sub=df[df.dataset==ds]
    plt.figure(figsize=(8,4.7))
    for mode,alpha,label in [('bp_task',0,'BP task only'),('bp_joint',1,'BP + alignment'),('local',.1,'Local alignment 0.1'),('local',1,'Local alignment 1.0'),('local',3,'Local alignment 3.0')]:
        v=sub[(sub['mode']==mode)&(np.isclose(sub.alpha,alpha))]
        av=v.groupby('epoch').test_acc.agg(['mean','std'])
        plt.plot(av.index,av['mean'],label=label,linewidth=2)
        plt.fill_between(av.index,av['mean']-av['std'],av['mean']+av['std'],alpha=.12)
    plt.xlabel('Training epochs');plt.ylabel('Mean branch test accuracy')
    plt.title({'digits':'Handwritten digits (8x8)','breast_cancer':'Breast cancer diagnosis'}[ds])
    plt.legend(loc='best',fontsize=8);plt.grid(alpha=.17);plt.tight_layout()
    plt.savefig(base/f'{ds}_accuracy.png',dpi=170);plt.close()
    plt.figure(figsize=(8,4.7))
    for mode,alpha,label in [('bp_task',0,'BP task only'),('bp_joint',1,'BP + alignment'),('local',.1,'Local alignment 0.1'),('local',1,'Local alignment 1.0')]:
        v=sub[(sub['mode']==mode)&(np.isclose(sub.alpha,alpha))]
        av=v.groupby('epoch').test_task_loss.mean()
        plt.plot(av.index,av.values,label=label,linewidth=2)
    plt.xlabel('Training epochs');plt.ylabel('Cross-entropy loss (test)')
    plt.title({'digits':'Handwritten digits (8x8)','breast_cancer':'Breast cancer diagnosis'}[ds])
    plt.legend(loc='best',fontsize=8);plt.grid(alpha=.17);plt.tight_layout()
    plt.savefig(base/f'{ds}_task_loss.png',dpi=170);plt.close()
    plt.figure(figsize=(8,4.7))
    for i in range(1,4):
       for mode,alpha,label in [('bp_joint',1,'BP joint'),('local',1,'Local')]:
         v=sub[(sub['mode']==mode)&(np.isclose(sub.alpha,alpha))]
         av=v.groupby('epoch')[f'variance_{i}'].mean()
         plt.plot(av.index,av.values,label=f'{label} hidden {i}',linewidth=1.7)
    plt.xlabel('Training epochs');plt.ylabel('Mean feature variance across samples')
    plt.title({'digits':'Handwritten digits (8x8)','breast_cancer':'Breast cancer diagnosis'}[ds])
    plt.legend(loc='best',fontsize=8);plt.grid(alpha=.17);plt.tight_layout()
    plt.savefig(base/f'{ds}_variances.png',dpi=170);plt.close()
    for mode,alpha in [('local',1),('local',.1)]:
      d=sub[(sub['mode']==mode)&(np.isclose(sub.alpha,alpha))]
      print(ds,mode,alpha, d.groupby('epoch').agg({'test_acc':'mean','train_acc':'mean','variance_1':'mean','variance_2':'mean','variance_3':'mean','align_1':'mean','align_2':'mean','align_3':'mean'}).round(4).to_string())

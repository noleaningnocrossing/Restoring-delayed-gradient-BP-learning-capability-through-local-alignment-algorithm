import pandas as pd,numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
p=Path(__file__).parent
main=p/'main'
cur=pd.read_csv(main/'curves.csv');final=pd.read_csv(main/'final.csv')
methods=['bp_task','bp_joint','local','innovation_raw','innovation_comp']
labels={'bp_task':'BP: task','bp_joint':'BP: joint','local':'Original local','innovation_raw':'Raw innovation','innovation_comp':'Compensated innovation','innovation_comp_shuffled':'Shuffled history','innovation_exact':'Exact innovation (diagnostic)'}
summary=final.groupby(['depth','method'],as_index=False).agg(n=('test_acc','size'),acc_mean=('test_acc','mean'),acc_sd=('test_acc','std'),train_acc=('train_acc','mean'),loss=('test_loss','mean'),last_var=('var_last','mean'),first_var=('var1','mean'),time_sec=('seconds','mean'))
summary.to_csv(p/'summary.csv',index=False)
# grouping error bars
fig,ax=plt.subplots(figsize=(10.3,5))
for j,m in enumerate(methods):
 a=summary[summary.method==m].sort_values('depth')
 xs=a.depth.values+.15*(j-2)
 ax.bar(xs,a.acc_mean.values*100,width=.145,label=labels[m],yerr=a.acc_sd.values*100,capsize=2)
ax.set_xticks([3,5,7]);ax.set_xticklabels(['3 hidden','5 hidden','7 hidden'])
ax.set_ylim(0,105);ax.set_ylabel('Test accuracy (%)');ax.set_title('120 epochs, Digits, three seeds (mean ± SD)');ax.grid(axis='y',alpha=.17);ax.legend(ncol=5,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.11));fig.tight_layout();fig.savefig(p/'depth_accuracy.png',dpi=180,bbox_inches='tight');plt.close(fig)
# accuracy vs epoch by depth
for d in [3,5,7]:
 sub=cur[cur.depth==d]
 fig,ax=plt.subplots(figsize=(9.2,5.2))
 for m in methods:
  rows=sub[sub.method==m].groupby('epoch',as_index=False).agg(m=('test_acc','mean'),s=('test_acc','std'))
  ax.plot(rows.epoch,rows.m*100,label=labels[m],linewidth=2)
  ax.fill_between(rows.epoch,(rows.m-rows.s.fillna(0))*100,(rows.m+rows.s.fillna(0))*100,alpha=.12)
 ax.set(xlabel='Epoch',ylabel='Test accuracy (%)',title=f'Digits: {d} hidden layers | test accuracy')
 ax.grid(alpha=.2);ax.legend(loc='lower right',fontsize=9,ncol=2);ax.set_ylim(0,100)
 fig.tight_layout();fig.savefig(p/f'accuracy_depth_{d}.png',dpi=180);plt.close(fig)
 # representation collapse / variance plot
 fig,ax=plt.subplots(figsize=(9.2,5.2))
 for m in methods:
  rows=sub[sub.method==m].groupby('epoch',as_index=False).agg(m=('var_last','mean'),s=('var_last','std'))
  ax.plot(rows.epoch,rows.m.clip(lower=1e-7),label=labels[m],linewidth=2)
 ax.set(xlabel='Epoch',ylabel='Last hidden layer mean sample variance',title=f'Digits: {d} hidden layers | representation variance')
 ax.set_yscale('log');ax.grid(alpha=.2);ax.legend(fontsize=9,ncol=2)
 fig.tight_layout();fig.savefig(p/f'variance_depth_{d}.png',dpi=180);plt.close(fig)
# time to thresholds by mean curve
T=[]
for (d,m),grp in cur.groupby(['depth','method']):
 mean=grp.groupby('epoch')['test_acc'].mean().sort_index()
 t90=mean[mean>=.9].index.min() if (mean>=.9).any() else None
 t95=mean[mean>=.95].index.min() if (mean>=.95).any() else None
 T.append({'depth':d,'method':m,'epoch90_first_logged':t90,'epoch95_first_logged':t95,'early_5_acc':mean.loc[5] if 5 in mean.index else None})
pd.DataFrame(T).to_csv(p/'thresholds.csv',index=False)
# Shuffled controls when available
others=[]
for name in ['shuffle','exact']:
 fp=p/name/'final.csv'
 if fp.exists():
  df=pd.read_csv(fp);df['experiment']=name;others.append(df)
if others:
 pd.concat(others).to_csv(p/'ablations.csv',index=False)
print(summary.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('\nThresholds:');print(pd.read_csv(p/'thresholds.csv').to_string(index=False))
print('\nAblations:')
if others:
 x=pd.concat(others)
 print(x.groupby(['depth','method'])['test_acc'].agg(['mean','std','count']).to_string())

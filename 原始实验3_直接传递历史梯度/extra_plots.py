from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent
main=pd.read_csv(root/'final.csv')
deep=pd.read_csv(root/'deep/final.csv')
combo=pd.concat([main,deep],ignore_index=True)
combo['acc_pct']=combo.test_acc*100
summ=combo.groupby(['depth','method']).agg(acc_pct=('acc_pct','mean'),std_pct=('acc_pct','std'),n=('acc_pct','count'),var_last=('var_last','mean')).reset_index()
summ.to_csv(root/'depth_extended_summary.csv',index=False)
fig,ax=plt.subplots(figsize=(9,5.5))
for method,name in [('bp_task','Full BP'),('local','Original Local'),('delay_joint','Direct delayed delta + local alignment')]:
    d=summ[summ.method==method].sort_values('depth')
    ax.errorbar(d.depth,d.acc_pct,yerr=d.std_pct.fillna(0),label=name,marker='o',capsize=3,linewidth=2)
ax.set(xlabel='Number of hidden layers',ylabel='Test accuracy (%)',title='Digits: direct delayed delta scales through 13 hidden layers')
ax.set_xticks(sorted(combo.depth.unique()));ax.set_ylim(0,104);ax.grid(alpha=.2);ax.legend(fontsize=9);fig.tight_layout();fig.savefig(root/'extended_depth_accuracy.png',dpi=180);plt.close(fig)

hopfiles=[]
for f in [root/'hops/final.csv',root/'hops_long/final.csv']:
    if f.exists():hopfiles.append(pd.read_csv(f))
if hopfiles:
    hop=pd.concat(hopfiles,ignore_index=True)
    hop.to_csv(root/'hop_all_final.csv',index=False)
    hsum=hop.groupby('hop').agg(test_acc=('test_acc','mean'),sd=('test_acc','std'),max_contexts=('max_contexts','mean'),delta_steps=('mean_delay_first','mean')).reset_index()
    hsum.to_csv(root/'hop_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(8.5,4.8))
    ax.errorbar(hsum.hop,hsum.test_acc*100,yerr=hsum.sd*100,capsize=3,linewidth=2,marker='o')
    ax.set(xlabel='Hop delay (mini-batch steps per layer)',ylabel='Test accuracy (%)',title='9 hidden layers: effect of per-hop delay')
    ax.set_xticks(hsum.hop);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(root/'hop_delay_accuracy.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.8))
    ax.plot(hsum.hop,hsum.max_contexts,marker='o')
    ax.set(xlabel='Hop delay (mini-batch steps per layer)',ylabel='Max pending activation contexts',title='Memory cost of longer delay: depth 9')
    ax.set_xticks(hsum.hop);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(root/'hop_memory.png',dpi=180);plt.close(fig)

print('Extended summary:')
print(summ.to_string(index=False, float_format=lambda x:f'{x:.4f}'))
if hopfiles:
    print('Hop summary:')
    print(hsum.to_string(index=False, float_format=lambda x:f'{x:.4f}'))

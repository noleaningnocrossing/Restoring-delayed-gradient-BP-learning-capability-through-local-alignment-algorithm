from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os
out=Path(os.environ.get('EXPERIMENT_DIR',str(Path(__file__).parent)))
df=pd.read_csv(out/'curves.csv'); final=pd.read_csv(out/'final.csv')
summ=final.groupby(['depth','method']).agg(mean=('test_acc','mean'),sd=('test_acc','std'),n=('test_acc','size'),
                                         var=('var_last','mean'),ce=('test_loss','mean'),time=('seconds','mean')).reset_index()
summ.to_csv(out/'summary.csv',index=False)
styles={'bp_task':'BP / task', 'bp_joint':'BP / joint', 'local':'Local / original',
        'delay_task':'Delayed δ / task', 'delay_joint':'Delayed δ / joint',
        'delay_snapshot':'Delayed δ / historical W'}
methods=['bp_task','bp_joint','local','delay_task','delay_joint']
fig,ax=plt.subplots(figsize=(9,5.5))
for m in methods:
    d=summ[summ.method==m].sort_values('depth')
    if not len(d):continue
    ax.errorbar(d.depth,d['mean']*100,yerr=d['sd'].fillna(0)*100,marker='o',capsize=3,label=styles.get(m,m),linewidth=1.75)
try:
    prev=pd.read_csv('/mnt/data/local_learning_experiment2/summary.csv')
    p=prev[prev.method=='innovation_comp']
    if len(p):ax.plot(p.depth,p.acc_mean*100,ls='--',marker='s',label='Previous: inverse innovation',alpha=.7)
except FileNotFoundError: pass
ax.set(xticks=sorted(summ.depth.unique()),xlabel='Number of hidden layers',ylabel='Test accuracy (%)',title='Digits: depth scaling after 120 epochs')
ax.set_ylim(0,103);ax.grid(alpha=.2);ax.legend(fontsize=9,ncol=2,loc='lower left');fig.tight_layout();fig.savefig(out/'depth_accuracy.png',dpi=175);plt.close(fig)
for depth in sorted(df.depth.unique()):
    d=df[df.depth==depth]
    fig,ax=plt.subplots(figsize=(9,5))
    for m in methods:
        mm=d[d.method==m]
        if not len(mm):continue
        vals=mm.groupby('epoch').test_acc.agg(['mean','std'])
        x=vals.index.values; y=vals['mean'].values*100;err=vals['std'].fillna(0).values*100
        line=ax.plot(x,y,label=styles[m],linewidth=1.7)[0]
        ax.fill_between(x,y-err,y+err,color=line.get_color(),alpha=.1)
    ax.set(xlabel='Epoch',ylabel='Test accuracy (%)',title=f'Digits: training progress ({depth} hidden layers)',ylim=(0,102));ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2);fig.tight_layout()
    fig.savefig(out/f'learning_depth_{depth}.png',dpi=175);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for m in methods:
        mm=d[d.method==m]
        if not len(mm):continue
        vals=mm.groupby('epoch').var_last.agg(['mean','std'])
        x=vals.index.values;y=vals['mean'].values;err=vals['std'].fillna(0).values
        line=ax.plot(x,y,label=styles[m],linewidth=1.7)[0]
        ax.fill_between(x,np.maximum(0,y-err),y+err,color=line.get_color(),alpha=.1)
    ax.set(xlabel='Epoch',ylabel='Variance of last hidden representation',title=f'Digits: representation variance ({depth} hidden layers)');ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2);fig.tight_layout()
    fig.savefig(out/f'variance_depth_{depth}.png',dpi=175);plt.close(fig)

# Time to threshold using recorded epochs only; first observed sample, not interpolation.
records=[]
for (dep,seed,m),g in df.groupby(['depth','seed','method']):
    for threshold in [.8,.9,.95]:
        win=g[g.test_acc>=threshold]
        records.append(dict(depth=dep,seed=seed,method=m,threshold=threshold,first_observed_epoch=int(win.epoch.min()) if len(win) else None))
pd.DataFrame(records).to_csv(out/'thresholds.csv',index=False)
print(summ[['depth','method','mean','sd','var','ce','time']].to_string(index=False,float_format=lambda x:f'{x:.5f}'))

#!/usr/bin/env python3
"""Summary figures, no additional models run."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
D=pd.read_csv(R/'all_metrics.csv')
D=D[D.freeze_start==-1]
end=D[D.epoch==25].copy()
cols=['test_accuracy','train_accuracy','train_ce','test_ce','probe_layer24_test','probe_layer37_test','probe_layer49_test','input_tanh_derivative','middle_tanh_derivative','output_tanh_derivative','input_branch_disagreement','middle_branch_disagreement','output_branch_disagreement','shallow_task_delta_rms','interface_task_delta_rms','deep_task_delta_rms','output_branch_agreement']
agg=end.groupby('condition')[cols].agg(['mean','std']);agg.to_csv(R/'summary.csv')
order=['none','input_only','output_only','full']
names=['No alignment','Input-side only','Output-side only','All layers']
x=np.arange(4)
fig,ax=plt.subplots(figsize=(9,5.5));width=.22
for k,(col,lab) in enumerate([('test_accuracy','Final classifier'),('probe_layer24_test','Linear probe at h24'),('probe_layer49_test','Linear probe at h49')]):
    vals=end.groupby('condition')[col].mean().reindex(order)*100
    ax.bar(x+(k-1)*width,vals,width,label=lab)
for seed,df in end.groupby('seed'):
    for i,condition in enumerate(order):
        vals=df[df.condition==condition]
        if not len(vals):continue
        ax.plot(i-width,vals.test_accuracy.values[0]*100,'o',ms=4,color='black',alpha=.6)
ax.set_xticks(x,names);ax.set_ylim(0,103);ax.set_ylabel('Test accuracy (%)');ax.set_title('Output-side vs input-side alignment: learned representations and final classifier')
ax.legend(loc='lower right');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(R/'probe_vs_classifier.png',dpi=170);plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(15,4.3),sharey=True)
for ax,(col,title) in zip(axes,[('test_accuracy','Original classifier'),('probe_layer24_test','Layer-24 ridge probe'),('probe_layer49_test','Layer-49 ridge probe')]):
    for condition,name in zip(order,names):
        z=D[D.condition==condition].groupby('epoch')[col].agg(['mean','std'])
        ax.plot(z.index,z['mean']*100,marker='o',ms=3,label=name)
        ax.fill_between(z.index,(z['mean']-z['std'].fillna(0))*100,(z['mean']+z['std'].fillna(0))*100,alpha=.10)
    ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.set_ylim(0,104)
axes[0].set_ylabel('Test accuracy (%)');axes[2].legend(loc='lower right',fontsize=8)
fig.suptitle('Class information and classifier accuracy during training (3 seeds)');fig.tight_layout();fig.savefig(R/'representation_over_time.png',dpi=170);plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(14,4.2))
for ax,(col,title) in zip(axes,[('output_tanh_derivative','Tanh mean derivative: output-side'),('output_branch_agreement','Branch top-1 agreement'),('deep_task_delta_rms','Current-task delta RMS: output-side')]):
    for cond,name in zip(order,names):
        z=D[D.condition==cond].groupby('epoch')[col].mean()
        ax.plot(z.index,z.values,marker='o',ms=3,label=name)
    ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
axes[2].legend(loc='best',fontsize=8);fig.tight_layout();fig.savefig(R/'output_diagnostics.png',dpi=170);plt.close(fig)

paths=[R/'shared_shallow_results.csv',R/'shared_shallow_seed33.csv']
frames=[pd.read_csv(p) for p in paths if p.exists()]
if frames:
    M=pd.concat(frames,ignore_index=True)
    M.to_csv(R/'shared_shallow_all.csv',index=False)
    pairs=M[M.epoch==25]
    pivot=pairs.pivot_table(index=['seed','source'],columns='model',values='test_acc')
    pivot.to_csv(R/'shared_shallow_summary.csv')
    seeds=sorted(pairs.seed.unique())
    fig,axes=plt.subplots(1,len(seeds),figsize=(4.3*len(seeds),4),squeeze=False)
    for ax,seed in zip(axes[0],seeds):
        table=pivot.loc[seed].reindex(index=['none','output_only'],columns=['none','output_only'])*100
        a=table.values
        ax.imshow(a,vmin=0,vmax=100,cmap='viridis')
        for i in range(2):
            for j in range(2):ax.text(j,i,f'{a[i,j]:.1f}%',ha='center',va='center',color='white' if a[i,j]<70 else 'black',fontsize=12,weight='bold')
        ax.set_title(f'Seed {seed}');ax.set_xticks([0,1],['No align','Output align']);ax.set_yticks([0,1],['No align','Output align']);ax.set_xlabel('Trainable upper-half algorithm');ax.set_ylabel('Shared shallow trajectory from')
    fig.suptitle('Same shallow weights at every tick: output-side attribution');fig.tight_layout();fig.savefig(R/'matched_shallow.png',dpi=170);plt.close(fig)
    print('MATCHED\n',pivot)
print('SUMMARY\n',end.groupby('condition')[['test_accuracy','probe_layer24_test','probe_layer49_test','output_tanh_derivative']].mean())

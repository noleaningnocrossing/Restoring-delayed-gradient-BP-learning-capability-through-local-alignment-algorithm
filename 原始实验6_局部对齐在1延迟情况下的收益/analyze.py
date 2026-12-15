#!/usr/bin/env python3
"""Aggregate round-6 runs; create diagnostics charts and reproducible summary."""
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from zipfile import ZipFile, ZIP_DEFLATED
O=Path(__file__).resolve().parent
frames={}
for name in ('curves','results','probes'):
    li=[]
    for folder in sorted((O/'workers').glob('w*')):
        p=folder/f'{name}.csv'
        if p.exists(): li.append(pd.read_csv(p))
    if not li: continue
    d=pd.concat(li,ignore_index=True).drop_duplicates()
    if name!='probes':d=d.sort_values(['method','alpha','seed']+(['epoch'] if name=='curves' else []))
    d.to_csv(O/f'{name}.csv',index=False)
    frames[name]=d
f=frames['results']; c=frames['curves']
s=f.groupby(['method','alpha'],as_index=False).agg(n=('test_acc','count'),acc_mean=('test_acc','mean'),acc_sd=('test_acc','std'),train_acc=('train_acc','mean'),test_ce=('test_ce','mean'),train_ce=('train_ce','mean'),last_var=('train_last_var','mean'),last_align=('train_last_align','mean'),sec=('elapsed_sec','mean'))
s.to_csv(O/'summary.csv',index=False)
print(s.to_string(index=False))
fig,ax=plt.subplots(figsize=(9,5))
e=s[s.method=='event_current']
ax.errorbar(e.alpha,e.acc_mean*100,yerr=e.acc_sd.fillna(0)*100,marker='o',capsize=3,label='Event + local alignment')
for method,label in [('bp_task','BP task'),('bp_joint','BP global alignment')]:
    q=s[s.method==method]
    if method=='bp_task' and len(q):ax.axhline(q.acc_mean.mean()*100,linestyle='--',label=label)
    if method=='bp_joint':
        for _,r in q.iterrows():ax.scatter([r.alpha],[r.acc_mean*100],marker='s',s=90,label=f'BP-Joint alpha={r.alpha:g}')
ax.set_xscale('symlog',linthresh=.01);ax.set_xticks(sorted(e.alpha.unique()));ax.set_xticklabels([f'{v:g}' for v in sorted(e.alpha.unique())]);ax.set_xlabel('Alignment weight alpha');ax.set_ylabel('Test accuracy (%)');ax.set_ylim(0,100);ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(O/'alpha_accuracy.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5))
for a in sorted(c[c.method=='event_current'].alpha.unique()):
    q=c[(c.method=='event_current')&(c.alpha==a)]
    curve=q.groupby('epoch')['test_acc'].mean()
    ax.plot(curve.index,curve.values*100,label=f'alpha={a:g}')
ax.set_xlabel('Epoch');ax.set_ylabel('Test accuracy (%)');ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(O/'learning_curves.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(15,4))
for a in sorted(c[c.method=='event_current'].alpha.unique()):
    q=c[(c.method=='event_current')&(c.alpha==a)]
    for ax,key in zip(axes,['train_last_align','train_last_var','test_ce']):
        curve=q.groupby('epoch')[key].mean()
        ax.plot(curve.index,curve.values,label=f'alpha={a:g}')
for ax,title in zip(axes,['Last hidden alignment MSE','Last hidden representation variance','Test cross-entropy']):
    ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
axes[0].legend(ncol=2,fontsize=8)
fig.tight_layout();fig.savefig(O/'representation_diagnostics.png',dpi=160);plt.close(fig)
if 'probes' in frames:
    q=frames['probes']; q=q[(q.method=='event_current')&(q.epoch==20)]
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for a in sorted(q.alpha.unique()):
        qq=q[q.alpha==a]
        x=np.arange(4)
        for k,col in enumerate(['cos_shallow5','cos_near_shallow','cos_near_deep','cos_deep14']):
            pass
        axes[0].plot(x,[qq[col].mean() for col in ['cos_shallow5','cos_near_shallow','cos_near_deep','cos_deep14']],marker='o',label=f'alpha={a:g}')
        axes[1].plot(x,[qq[col].mean() for col in ['ratio_shallow5','ratio_near_shallow','ratio_near_deep','ratio_deep14']],marker='o',label=f'alpha={a:g}')
    for ax in axes:
        ax.set_xticks(range(4));ax.set_xticklabels(['shallow5','5-19','20-34','deep35-48']);ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=7)
    axes[0].set_title('Current alignment vs current task gradient cosine (epoch 20)')
    axes[1].set_title('Norm(local alignment gradient) / Norm(task gradient)')
    axes[1].set_yscale('symlog',linthresh=.01)
    fig.tight_layout();fig.savefig(O/'gradient_alignment_probe.png',dpi=160);plt.close(fig)

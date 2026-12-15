#!/usr/bin/env python3
"""Aggregate matched-seed LR sweep, plots, and gradient probes (no web needed)."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

ROOT=Path(__file__).parent
LABELS={'bp_task':'Full BP','hidden_delay':'Exact hidden-delay','full_delay':'Exact full-delay',
        'event_current':'Event / current W','event_snapshot':'Event / historical W'}
COLORS=dict(zip(LABELS,plt.rcParams['axes.prop_cycle'].by_key()['color'][:len(LABELS)]))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})

def summarize():
    base=[];curves=[]
    for seed in [11,22]:
        a=ROOT/f'seed{seed}'
        if (a/'results.csv').exists():base.append(pd.read_csv(a/'results.csv'))
        if (a/'curves.csv').exists():curves.append(pd.read_csv(a/'curves.csv'))
    assert base and curves
    d=pd.concat(base,ignore_index=True); c=pd.concat(curves,ignore_index=True)
    d.to_csv(ROOT/'all_results.csv',index=False);c.to_csv(ROOT/'all_curves.csv',index=False)
    ag=d.groupby(['lr','method']).agg(n=('test_acc','size'),finite_n=('finite','sum'),
        accuracy=('test_acc','mean'),sd=('test_acc','std'),cross_entropy=('test_loss','mean'),
        train_acc=('train_acc','mean'),time_sec=('seconds','mean')).reset_index()
    ag.to_csv(ROOT/'summary.csv',index=False)
    if (ROOT/'seed33/results.csv').exists():
        e=pd.read_csv(ROOT/'seed33/results.csv')
        pd.concat([d,e],ignore_index=True).to_csv(ROOT/'all_available_results.csv',index=False)
    return d,c,ag

def plot_lr(d,ag):
    fig,ax=plt.subplots(figsize=(9.2,5.0))
    for m in LABELS:
        t=ag[ag.method==m].sort_values('lr')
        if not len(t):continue
        y=t.accuracy.to_numpy()*100
        err=np.nan_to_num(t.sd.to_numpy()*100)
        ax.errorbar(t.lr,y,yerr=err,marker='o',linewidth=1.8,markersize=5,
                    label=LABELS[m],capsize=3,color=COLORS[m])
    ax.set_xlabel('Learning rate (constant SGD)');ax.set_ylabel('Test accuracy (%)')
    ax.set_ylim(0,101);ax.set_xticks(sorted(ag.lr.unique()))
    ax.grid(axis='y',alpha=.2);ax.legend(loc='lower left',fontsize=8,ncol=2)
    ax.set_title('49-layer Tanh MLP: learning-rate sensitivity (2 seeds, 25 epochs)')
    fig.tight_layout();fig.savefig(ROOT/'lr_accuracy.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.2,5.0))
    for m in LABELS:
        t=ag[ag.method==m].sort_values('lr')
        if not len(t):continue
        ax.plot(t.lr,t.cross_entropy,marker='o',linewidth=1.8,label=LABELS[m],color=COLORS[m])
    ax.set_xlabel('Learning rate (constant SGD)');ax.set_ylabel('Mean test cross-entropy')
    ax.set_xticks(sorted(ag.lr.unique()));ax.grid(alpha=.18);ax.legend(fontsize=8,ncol=2)
    ax.set_title('49-layer Tanh MLP: final test loss')
    fig.tight_layout();fig.savefig(ROOT/'lr_loss.png',bbox_inches='tight');plt.close(fig)
    heat=ag.pivot(index='method',columns='lr',values='accuracy').reindex(LABELS)
    fig,ax=plt.subplots(figsize=(9,3.7))
    vals=heat.to_numpy()*100
    im=ax.imshow(vals,vmin=0,vmax=100,cmap='viridis',aspect='auto')
    ax.set_xticks(range(len(heat.columns)),[f'{v:.3f}' for v in heat.columns]);ax.set_yticks(range(len(heat.index)),[LABELS[k] for k in heat.index])
    ax.set_xlabel('Learning rate');ax.set_title('49-layer test accuracy (%)')
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if np.isfinite(vals[i,j]):ax.text(j,i,f'{vals[i,j]:.1f}',ha='center',va='center',color='white' if vals[i,j]<70 else 'black',fontsize=9)
            else:ax.text(j,i,'DIVERGED',ha='center',va='center',color='red',fontsize=8)
    fig.colorbar(im,ax=ax,label='Test accuracy (%)',shrink=.78)
    fig.tight_layout();fig.savefig(ROOT/'lr_heatmap.png',bbox_inches='tight');plt.close(fig)

def plot_curve(c,lr=.05):
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for m in LABELS:
        t=c[(c.lr==lr)&(c.method==m)]
        if t.empty:continue
        agg=t.groupby('epoch').agg(acc=('test_acc','mean'),loss=('test_loss','mean')).reset_index()
        axs[0].plot(agg.epoch,agg.acc*100,'o-',label=LABELS[m],color=COLORS[m],markersize=3)
        axs[1].plot(agg.epoch,agg.loss,'o-',label=LABELS[m],color=COLORS[m],markersize=3)
    axs[0].set_ylabel('Test accuracy (%)');axs[1].set_ylabel('Test cross-entropy')
    for ax in axs:
        ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    axs[0].legend(loc='lower right',fontsize=7)
    fig.suptitle(f'49-layer learning curves, lr={lr}, 2 seeds')
    fig.tight_layout();fig.savefig(ROOT/f'learning_lr_{str(lr).replace(".","p")}.png',bbox_inches='tight');plt.close(fig)

def plot_gradient():
    p=ROOT/'gradient_probe.csv'
    if not p.exists():return
    d=pd.read_csv(p);d=d[d.region=='all']
    gr=d.groupby(['lr','kind','method']).agg(cos=('cosine','median'),rel=('relerr','median')).reset_index()
    gr.to_csv(ROOT/'gradient_probe_summary.csv',index=False)
    mm=['bp_task','hidden_delay','event_current'];lrs=sorted(gr.lr.unique())
    fig,axs=plt.subplots(2,2,figsize=(10.7,7.5))
    for col,kind in enumerate(['staleness','version']):
        for row,metric in enumerate(['cos','rel']):
            ax=axs[row,col];x=np.arange(len(mm));width=.34
            for i,lr in enumerate(lrs):
                y=[]
                for m in mm:
                    sel=gr[(gr.lr==lr)&(gr.kind==kind)&(gr.method==m)]
                    y.append(sel.iloc[0][metric] if len(sel) else np.nan)
                ax.bar(x+(i-.5)*width,y,width,label=f'LR {lr:g}')
            ax.set_xticks(x,[LABELS[k] for k in mm],rotation=12,ha='right',fontsize=8)
            ax.set_ylabel('Median cosine' if metric=='cos' else 'Median relative error')
            ax.grid(axis='y',alpha=.18)
            ax.set_title(f'{kind}: {metric}')
            if row==0:ax.legend(fontsize=8)
    fig.suptitle('One-step gradient diagnostics (49 hidden layers; seed 11; first 8 epochs)')
    fig.tight_layout();fig.savefig(ROOT/'gradient_diagnostics.png',bbox_inches='tight');plt.close(fig)

def long60():
    p=ROOT/'long60/results.csv'
    if p.exists():
        d=pd.read_csv(p);d.to_csv(ROOT/'long60_results.csv',index=False)
        if (ROOT/'long60/curves.csv').exists():
            c=pd.read_csv(ROOT/'long60/curves.csv')
            fig,ax=plt.subplots(figsize=(9,5))
            for m in ['bp_task','hidden_delay','event_current']:
                t=c[c.method==m]
                if not len(t):continue
                ag=t.groupby('epoch').test_acc.agg(['mean','std']).reset_index()
                ax.plot(ag.epoch,ag['mean']*100,marker='o',label=LABELS[m],color=COLORS[m])
                sd=ag['std'].fillna(0)*100
                ax.fill_between(ag.epoch,ag['mean']*100-sd,ag['mean']*100+sd,alpha=.13,color=COLORS[m])
            ax.set_xlabel('Epoch');ax.set_ylabel('Test accuracy (%)');ax.set_title('Learning-rate 0.02: extended 60-epoch training, 2 seeds')
            ax.grid(alpha=.2);ax.legend()
            fig.tight_layout();fig.savefig(ROOT/'long60_accuracy.png',bbox_inches='tight');plt.close(fig)

if __name__=='__main__':
    d,c,ag=summarize();plot_lr(d,ag)
    for lr in [.02,.05]:plot_curve(c,lr)
    plot_gradient();long60()
    print('saved',len(d),'runs; summary:',str(ROOT/'summary.csv'))

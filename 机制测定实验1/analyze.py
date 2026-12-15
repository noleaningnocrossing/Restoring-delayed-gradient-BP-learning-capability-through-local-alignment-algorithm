#!/usr/bin/env python3
"""Produce research figures and tables for local alignment mechanism diagnostics."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path('/mnt/data/local_learning_mechanism')
x=pd.read_csv(D/'curves.csv'); y=pd.read_csv(D/'layer_diagnostics.csv'); p=pd.read_csv(D/'probes.csv')
x['condition']=x.apply(lambda r:f'full_alpha_{r.alpha:g}' if r.intervention=='full' else r.intervention,axis=1)
fin=x[x.epoch==25].copy()
order=['none','random_orth','shallow_only','parallel','orthogonal','full_alpha_0.5','full_alpha_1','deep_only']
fin.groupby('condition',as_index=False).agg(n=('test_acc','size'),accuracy_mean=('test_acc','mean'),accuracy_sd=('test_acc','std'),train_acc_mean=('train_acc','mean'),ce_mean=('test_ce','mean'),late_var=('var_last','mean'),late_align=('align_last','mean')).to_csv(D/'ablation_summary.csv',index=False)
fin[['seed','alpha','condition','test_acc','train_acc','test_ce','var_last','align_last']].sort_values(['condition','seed']).to_csv(D/'ablation_final.csv',index=False)

fig,ax=plt.subplots(figsize=(10.5,5.2))
pos=np.arange(len(order))
for i,condition in enumerate(order):
    vals=fin[fin.condition==condition].set_index('seed').test_acc*100
    ax.bar(i,vals.mean(),width=.6,alpha=.65)
    for j,(seed,val) in enumerate(vals.items()):
        ax.scatter(i+(.11*(j-1)),val, s=28,zorder=3)
    ax.text(i,vals.mean()+2.1,f'{vals.mean():.1f}',ha='center',fontsize=9)
ax.set_xticks(pos,labels=['No align','Random orth.','Shallow only','Parallel only','Orthogonal only','Full a=0.5','Full a=1','Deep only'],rotation=28,ha='right')
ax.set_ylabel('Test accuracy (%)');ax.set_ylim(0,108)
ax.set_title('49-hidden-layer Event: alignment interventions (LR=0.05, 25 epochs)')
ax.grid(axis='y',alpha=.22);fig.tight_layout();fig.savefig(D/'ablation_accuracy.png',dpi=175);plt.close(fig)

fig,ax=plt.subplots(figsize=(8.3,4.6))
for cond in ['none','full_alpha_1','deep_only','full_alpha_0.5']:
    g=x[x.condition==cond].groupby('epoch').test_acc.mean()*100
    ax.plot(g.index,g.values,marker='o',label=cond.replace('full_alpha_','full α='))
ax.set_ylabel('Mean test accuracy (%)');ax.set_xlabel('Epoch');ax.set_ylim(0,100)
ax.set_title('Training dynamics across 3 matched seeds');ax.legend();ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(D/'accuracy_trajectories.png',dpi=175);plt.close(fig)

fig,ax=plt.subplots(figsize=(8.2,4.6))
w=y[y.segment=='deep_32_48']
for name in ['none','full','deep_only']:
    z=w[w.method==name].groupby('epoch').deriv.mean()
    ax.plot(z.index,z.values,marker='o',label=name)
ax.set_ylabel('Mean tanh derivative (1 - h²)');ax.set_xlabel('Epoch');ax.set_ylim(.65,1.015)
ax.set_title('Output-side hidden layers 32–48: tanh derivative');ax.legend();ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(D/'deep_tanh_derivative.png',dpi=175);plt.close(fig)

fig,ax=plt.subplots(figsize=(8.2,4.6))
for name in ['none','full','deep_only']:
    z=w[w.method==name].groupby('epoch').task_delta_rms.mean()
    ax.plot(z.index,z.values,marker='o',label=name)
ax.set_ylabel('RMS of current-task backpropagated delta');ax.set_xlabel('Epoch')
ax.set_title('Offline task gradient signal: output-side hidden layers');ax.legend();ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(D/'deep_delta_rms.png',dpi=175);plt.close(fig)

fig,ax=plt.subplots(figsize=(8.2,4.6))
for name in ['none','full','deep_only']:
    z=w[w.method==name].groupby('epoch').layer_align.mean()
    ax.plot(z.index,z.values,marker='o',label=name)
ax.set_ylabel('Mean deep-layer branch alignment loss');ax.set_xlabel('Epoch')
ax.set_title('Output-side representation disagreement');ax.legend();ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(D/'deep_branch_disagreement.png',dpi=175);plt.close(fig)

fig,ax=plt.subplots(figsize=(9,4.6))
q=p[(p.intervention=='full')&(p.t>100)]
keys=['all_cos_hist_oracle','all_cos_hist_align','all_cos_align_oracle']
labels=['Old-task vs current oracle','Old-task vs local align','Local align vs current oracle']
ax.boxplot([q[k].dropna() for k in keys],tick_labels=labels)
ax.axhline(0,linewidth=.8,linestyle='--')
ax.set_ylabel('Cosine similarity');ax.set_title('Offline gradient comparisons, 49-layer Event, α=1')
ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(D/'gradient_cosines.png',dpi=175);plt.close(fig)

probesum=[]
for seed in [11,22]:
    z=q[q.seed==seed]
    d={'seed':seed,'n_checkpoints':len(z)}
    for k in keys+['all_align_to_hist','all_frac_orth_align']:
        d[k+'_median']=float(z[k].median())
    probesum.append(d)
pd.DataFrame(probesum).to_csv(D/'gradient_probe_summary.csv',index=False)
print('FINALS')
print(fin.pivot_table(index='condition',columns='seed',values='test_acc').round(4).to_string())
print('DERIV_FINAL')
print(w[w.epoch==25].groupby('method')[['deriv','task_delta_rms','layer_align']].mean().round(4).to_string())
print('GRAD_PROBE')
print(pd.DataFrame(probesum).round(4).to_string(index=False))

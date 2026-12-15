#!/usr/bin/env python3
"""Aggregate all available Stage C atomic run files. Never average early-stopped
final observations with epoch-25 scores as if they were comparable outcomes."""
import json, csv, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent

def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r.keys()))
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

data=[]
for file in sorted((P/'runs').glob('*.json')):
    o=json.loads(file.read_text());c=o['config'];f=o['final'];data.append({**f,'file':file.name})
write_csv(P/'all_runs.csv',data)
G=defaultdict(list)
for r in data:G[(r['phase'],r['act'],r['init'],r['res'],r['H'],r['lr'],r['delay'],r['alpha'],r['epochs'])].append(r)
summary=[]
for k,items in sorted(G.items()):
    ok=[r for r in items if r['reason']=='completed' and r['epoch']==r['epochs']]
    bad=[r for r in items if r not in ok]
    r=dict(zip(['phase','act','init','res','H','lr','delay','alpha','epochs'],k))
    r.update(n=len(items),complete=len(ok),stopped=len(bad),mean_accuracy_completed=(np.mean([x['test_acc'] for x in ok]) if ok else ''),mean_accuracy_last_observed=np.mean([x['test_acc'] for x in items]),mean_train_ce_completed=(np.mean([x['train_ce'] for x in ok]) if ok else ''),seeds=','.join(str(x['seed']) for x in sorted(items,key=lambda z:z['seed'])),failed_seeds=','.join(str(x['seed']) for x in bad))
    summary.append(r)
write_csv(P/'summary.csv',summary)
S={ (r['phase'],r['act'],r['init'],r['res'],r['H'],r['lr'],r['seed'],r['delay'],r['alpha'],r['epochs']):r for r in data}
paired=[]
keys=sorted(set((r['phase'],r['act'],r['init'],r['res'],r['H'],r['lr'],r['seed'],r['delay'],r['epochs']) for r in data if r['delay']>0))
for k in keys:
    sub=k[:-1];e=k[-1]
    r0=S.get((*sub,0.0,e));r1=S.get((*sub,1.0,e))
    if r0 is None or r1 is None:continue
    bp_key=(*k[:7],0,0.,e)
    bp=S.get(bp_key)
    ok0=r0['reason']=='completed';ok1=r1['reason']=='completed'
    row=dict(zip(['phase','act','init','res','H','lr','seed','delay','epochs'],k))
    row.update(bp_acc=(bp['test_acc'] if bp and bp['reason']=='completed' else ''),bp_completed=(bp['reason']=='completed' if bp else ''),noalign_acc25=(r0['test_acc'] if ok0 else ''),align_acc25=(r1['test_acc'] if ok1 else ''),noalign_completed=ok0,align_completed=ok1,noalign_last_acc=r0['test_acc'],align_last_acc=r1['test_acc'],noalign_stopped_epoch=(r0['epoch'] if not ok0 else ''),align_stopped_epoch=(r1['epoch'] if not ok1 else ''),paired_gain_pp=(100*(r1['test_acc']-r0['test_acc']) if ok0 and ok1 else ''))
    paired.append(row)
write_csv(P/'paired.csv',paired)

# Figure 1. Activation-only viable sync-BP conditions. Bars use final accuracy
# for completed jobs; early stopped marked by X at the group mean LAST observed.
fig,ax=plt.subplots(figsize=(11,5.1))
labels=[('Tanh / Xavier', 'tanh','xavier',.1,5),('ReLU / He','relu','he',.02,3),('ReLU / He','relu','he',.05,3),('GELU / He','gelu','he',.02,3),('SiLU / He','silu','he',.02,3)]
N=len(labels);x=np.arange(N);width=.25
for j,(d,a) in enumerate(((0,0),(4,0),(4,1))):
    vals=[];failed=[]
    for _,act,init,lr,n in labels:
        item=next((v for v in summary if v['phase']=='activation' and v['act']==act and v['init']==init and v['H']==25 and v['lr']==lr and v['delay']==d and v['alpha']==a and v['epochs']==25),None)
        vals.append((100*item['mean_accuracy_completed'] if item and item['complete']==item['n'] else np.nan))
        failed.append(item['stopped'] if item else 0)
    ax.bar(x+(j-1)*width,[0 if np.isnan(z) else z for z in vals],width,label=['BP','Event α=0','Event α=1'][j],alpha=.8)
    for xx,v,nfail in zip(x+(j-1)*width,vals,failed):
        if np.isnan(v):ax.plot(xx,2,'x',color='black',markersize=8)
ax.set_xticks(x);ax.set_xticklabels([f'{label}\nLR={lr}' for label,act,init,lr,n in labels]);ax.set_ylabel('Test accuracy at epoch 25 (%)');ax.set_ylim(0,105);ax.legend(loc='upper center',ncol=3)
ax.set_title('Stage C: Activation, no residual (X = at least one numerical failure)');ax.grid(axis='y',alpha=.15)
fig.tight_layout();fig.savefig(P/'activation_results.png',dpi=175);plt.close(fig)

# Figure 2. Residual effective conditions: separate actual completed means and
# nonfinite counts; no misleading last-checkpoint accuracy for failed runs.
labels=[('Tanh / LR .10','tanh',.1),('ReLU / LR .02','relu',.02),('ReLU / LR .05','relu',.05),('GELU / LR .02','gelu',.02),('GELU / LR .05','gelu',.05),('GELU / LR .10','gelu',.1)]
fig,ax=plt.subplots(figsize=(11,5.1));x=np.arange(len(labels))
for j,(d,a) in enumerate(((0,0),(4,0),(4,1))):
    height=[];failed=[]
    for _,act,lr in labels:
        item=next((v for v in summary if v['phase']=='residual' and v['act']==act and v['init']=='xavier' and v['H']==25 and v['lr']==lr and v['delay']==d and v['alpha']==a and v['epochs']==25),None)
        if not item:
            height.append(0);failed.append(0);continue
        height.append((100*item['mean_accuracy_completed']) if item['complete'] else 0)
        failed.append(item['stopped'])
    offset=x+(j-1)*.25
    ax.bar(offset,height,.25,label=['BP','Event α=0','Event α=1'][j],alpha=.8)
    for xx,fail in zip(offset,failed):
        if fail:ax.text(xx,5,f'×{fail}',ha='center',fontsize=8,rotation=90)
ax.set_xticks(x);ax.set_xticklabels([z[0] for z in labels]);ax.set_ylabel('Mean accuracy of completed runs at epoch 25 (%)');ax.set_ylim(0,115)
ax.legend(ncol=3,loc='upper center');ax.grid(axis='y',alpha=.15)
ax.set_title('Residual networks: runs that stopped early are marked ×n, not averaged')
fig.tight_layout();fig.savefig(P/'residual_results.png',dpi=175);plt.close(fig)

# Key case, GELU residual 5 seeds: a single-image visual comparing completion.
case=[r for r in paired if r['phase']=='residual' and r['act']=='gelu' and r['lr']==.05 and r['epochs']==25]
if case:
    case=sorted(case,key=lambda r:r['seed']);fig,ax=plt.subplots(figsize=(8,4.5));z=np.arange(len(case))
    # BP and aligned 25-epoch accuracies only; annotate failure in noalign
    ax.plot(z,[100*r['bp_acc'] for r in case],'o-',label='Sync BP')
    ax.plot(z,[100*r['align_acc25'] for r in case],'s-',label='Event α=1')
    for i,r in enumerate(case):ax.text(i,89,'Event α=0: stopped',rotation=90,ha='center',va='top',fontsize=8,alpha=.7)
    ax.set_xticks(z);ax.set_xticklabels([str(r['seed']) for r in case]);ax.set_ylim(80,100);ax.set_ylabel('Test accuracy (%)');ax.set_xlabel('Paired seed');ax.set_title('Residual GELU, LR=0.05, 4-step delay (5 seeds)');ax.legend(loc='upper right');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(P/'gelu_residual_five_seeds.png',dpi=175);plt.close(fig)
print('runs',len(data),'groups',len(summary),'pairs',len(paired))

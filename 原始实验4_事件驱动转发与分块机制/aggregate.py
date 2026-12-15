"""Consolidate fixed-budget 25-epoch runs, create plots and a portable summary."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent
sources=['primary','main13','depth25','depth25vers','depth49bp','depth49delay','depth49event','depth49block','depth49snap',
         'seed22d9','seed22d13','seed22d25a','seed22d25b','seed22d49a','seed22d49delay','seed22d49event','seed22d49block','seed22d49snap',
         'seed11_bp_joint','seed11local','seed22local','depth13log25','depth49block8snap','depth49block16snap','depth49block32snap']
# Prefer exact 25-epoch runs when duplicate seed/depth/method entries exist.
allrows=[];meta={}; curves=[]
for p in sources:
    folder=root/p
    ff=folder/'final.csv';cf=folder/'curves.csv'
    if not ff.exists() or not cf.exists():continue
    df=pd.read_csv(ff);cc=pd.read_csv(cf)
    for _,v in df.iterrows():
        key=(int(v.depth),int(v.seed),str(v.method))
        selected=cc[(cc.depth==key[0])&(cc.seed==key[1])&(cc.method==key[2])&(cc.epoch==25)]
        if len(selected)==0:continue
        r=selected.iloc[-1].to_dict(); rec=v.to_dict()
        rec.update(dict(test_acc=r['test_acc'],test_loss=r['test_loss'],var_last=r['var_last'],elapsed_sec=r['elapsed_sec'],
                        epoch=25,source=p))
        # prefer source training exactly 25 epochs
        pref=(int(v.epochs)==25)
        if key not in meta or pref:
            meta[key]=rec
    curves.append(cc.assign(source=p))
result=pd.DataFrame(meta.values()).sort_values(['depth','seed','method']).reset_index(drop=True)
result.to_csv(root/'all_final_25ep.csv',index=False)
main=result[result.method.isin(['bp_task','bp_joint','local','delay1','event','block4','block4_snapshot'])]
agg=main.groupby(['depth','method'],as_index=False).agg(acc=('test_acc','mean'),sd=('test_acc','std'),n=('test_acc','size'),
                 loss=('test_loss','mean'),var=('var_last','mean'),runtime=('elapsed_sec','mean'),
                 buffer=('peak_extra_mib','mean'),stage_delay=('avg_stage_delay','mean'))
agg.to_csv(root/'summary_25ep.csv',index=False)
print((agg.pivot(index='depth',columns='method',values='acc')*100).round(2).to_string())
# Accuracy depth (all 2-seed)
fig,ax=plt.subplots(figsize=(9.5,5.8))
for method in ['bp_task','bp_joint','local','delay1','event','block4','block4_snapshot']:
    s=agg[agg.method==method].sort_values('depth')
    ax.plot(s.depth,s.acc*100,marker='o',lw=2,label=method)
ax.set(xlabel='Hidden-layer count',ylabel='Test accuracy (%)',title='Experiment 4: 25 epochs, Digits, 2 seeds')
ax.set_xticks([9,13,25,49]);ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=9);fig.tight_layout();fig.savefig(root/'accuracy_by_depth.png',dpi=160);plt.close(fig)
# memory cost across approaches
fig,ax=plt.subplots(figsize=(9.3,5.5))
for method in ['delay1','event','block4','block4_snapshot']:
    s=agg[agg.method==method].sort_values('depth')
    ax.plot(s.depth,s.buffer,marker='o',lw=2,label=method)
# exact update log with one seed
logs=result[result.method=='block4_log'].sort_values('depth')
ax.scatter(logs.depth,logs.peak_extra_mib,marker='D',s=62,label='block4_log (seed 11)')
ax.set(xlabel='Hidden-layer count',ylabel='Peak relaying buffers (MiB)',title='Extra stored contexts/parameter history (not total peak RSS)')
ax.set_xticks([9,13,25,49]);ax.grid(alpha=.2);ax.legend(fontsize=9);fig.tight_layout();fig.savefig(root/'buffer_memory.png',dpi=160);plt.close(fig)
# CPU runtime
fig,ax=plt.subplots(figsize=(9.3,5.5))
for method in ['bp_task','delay1','event','block4','block4_snapshot']:
    s=agg[agg.method==method].sort_values('depth')
    ax.plot(s.depth,s.runtime,marker='o',lw=2,label=method)
ax.set(xlabel='Hidden-layer count',ylabel='Sequential CPU runtime for 25 epochs (s)',title='Runtime: sequential simulation, no real pipeline parallelism')
ax.set_xticks([9,13,25,49]);ax.grid(alpha=.2);ax.legend(fontsize=9);fig.tight_layout();fig.savefig(root/'runtime_cpu.png',dpi=160);plt.close(fig)
# 49 curves seed 11 source, ensure epoch25 (one per method)
fig,ax=plt.subplots(figsize=(9.3,5.5))
for method in ['bp_task','bp_joint','local','delay1','event','block4','block4_snapshot']:
    key=(49,11,method)
    if key not in meta:continue
    folder=root/meta[key]['source']
    cc=pd.read_csv(folder/'curves.csv')
    sub=cc[(cc.depth==49)&(cc.seed==11)&(cc.method==method)&(cc.epoch<=25)].sort_values('epoch')
    ax.plot(sub.epoch,sub.test_acc*100,marker='.',lw=1.7,label=method)
ax.set(xlabel='Epoch',ylabel='Test accuracy (%)',title='49 hidden layers: training trajectory (seed 11)')
ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(root/'depth49_curves.png',dpi=160);plt.close(fig)
# block size stress
b=result[(result.depth==49)&(result.seed==11)&result.method.isin(['block4_snapshot','block8_snapshot','block16_snapshot','block32_snapshot','event'])].copy()
b['block_size']=b.method.map(dict(block4_snapshot=4,block8_snapshot=8,block16_snapshot=16,block32_snapshot=32,event=49))
b=b.sort_values('block_size');b.to_csv(root/'block_size_stress_49.csv',index=False)
fig,ax=plt.subplots(figsize=(8.8,5))
ax.plot(b.block_size,b.test_acc*100,marker='o',lw=2)
ax.set(xlabel='Layers processed per relay tick (block size)',ylabel='Test accuracy (%)',title='49-layer packet hop size, seed 11, 25 epochs')
ax.grid(alpha=.2);ax.set_xticks(b.block_size);fig.tight_layout();fig.savefig(root/'block_size_49.png',dpi=160);plt.close(fig)
print('save',root)

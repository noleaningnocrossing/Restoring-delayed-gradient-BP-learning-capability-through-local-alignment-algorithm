from pathlib import Path
import pandas as pd,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
S=[]
for f in sorted((ROOT/'snapshot_runs').glob('*.json')):
    ob=json.loads(f.read_text());S.append(ob['final'])
ss=pd.DataFrame(S)
ss.to_csv(ROOT/'snapshot_results.csv',index=False)
L=[];C=[]
for f in sorted((ROOT/'long60'/'runs').glob('*.json')):
    ob=json.loads(f.read_text());L.append(ob['final']);C+=ob['curves']
ll=pd.DataFrame(L);cc=pd.DataFrame(C)
ll.to_csv(ROOT/'long60_results.csv',index=False);cc.to_csv(ROOT/'long60_curves.csv',index=False)
print('\nSnapshot:')
print(ss.groupby(['lr','alpha']).agg(n=('seed','size'),acc=('test_acc','mean'),ce=('test_ce','mean')).to_string())
print('\nLong60:')
print(ll.groupby(['max_delay','alpha']).agg(n=('seed','size'),acc=('test_acc','mean'),ce=('test_ce','mean')).to_string())
print('\nLong60 per seed:')
print((ll.pivot(index='seed',columns=['max_delay','alpha'],values='test_acc')*100).round(2).to_string())
fig,axs=plt.subplots(1,5,figsize=(16,3.6),sharey=True,layout='constrained')
for ax,(s,g) in zip(axs,cc.groupby('seed')):
 for (d,a),v in g.groupby(['max_delay','alpha']):
    label='BP' if d==0 else ('Delay4 no alignment' if a==0 else 'Delay4 alignment')
    v=v.sort_values('epoch')
    ax.plot(v.epoch,v.test_acc*100,marker='.',label=label)
 ax.set_title(f'Seed {s}')
 ax.set_xlabel('Epoch');ax.set_xlim(0,60);ax.set_ylim(0,101);ax.grid(alpha=.2)
axs[0].set_ylabel('Test accuracy (%)');axs[-1].legend(loc='lower left',fontsize=8)
fig.suptitle('Depth 25, lr=0.10, 4-tick distributed delay: long training',fontsize=13)
fig.savefig(ROOT/'long60_trajectories.png',dpi=165);plt.close(fig)

# For each seed, compare 25 epoch vs 60 epoch
M=pd.read_csv(ROOT/'results.csv')
early=M[(M.depth==25)&(M.lr==.1)&(M.max_delay.isin([0,4]))][['seed','max_delay','alpha','test_acc']].rename(columns={'test_acc':'acc25'})
compare=early.merge(ll[['seed','max_delay','alpha','test_acc']].rename(columns={'test_acc':'acc60'}),on=['seed','max_delay','alpha'])
compare['change_pp']=(compare.acc60-compare.acc25)*100
compare.to_csv(ROOT/'long25_vs_60.csv',index=False)

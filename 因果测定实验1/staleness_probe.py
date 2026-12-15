"""Offline one-step delayed-vs-current same-sample gradient quality probes.
Reuses identical original Event training code; does not use probe to update parameters.
"""
import argparse,time,sys
from pathlib import Path
import pandas as pd,torch
sys.path.insert(0,str((Path(__file__).resolve().parent/'reference').resolve()))
import mechanism as mech
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,default=[11,22]);a=ap.parse_args()
    for seed in a.seeds:
        for intervention,alpha in [('none',0.),('deep_only',1.)]:
            tic=time.perf_counter()
            curves,probes=mech.train(seed=seed,alpha=alpha,lr=.05,epochs=25,mode='current',intervention=intervention,probe=True,depth=49)
            df=pd.DataFrame(probes);df['condition']=intervention
            df.to_csv(ROOT/'staleness_probes.csv',mode='a',index=False,header=not (ROOT/'staleness_probes.csv').exists())
            print('DONE PROBE',seed,intervention,'n=',len(probes),'acc',round(curves[-1]['test_acc']*100,1),'elapsed',round(time.perf_counter()-tic,1),flush=True)

"""Two-branch adjacent-local-loss vs end-to-end BP on sklearn classic datasets.
Reproducible experiment; PyTorch only uses two adjacent losses for each local layer update.
"""
import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATASETS = {'digits': load_digits, 'breast_cancer': load_breast_cancer, 'wine': load_wine}

class TwoBranchNet(nn.Module):
    def __init__(self, in_features, n_classes, hidden=(64,64,64)):
        super().__init__()
        dims = [in_features, *hidden, n_classes]
        self.a = nn.ModuleList(nn.Linear(dims[i], dims[i+1]) for i in range(len(dims)-1))
        self.b = nn.ModuleList(nn.Linear(dims[i], dims[i+1]) for i in range(len(dims)-1))
        self.depth = len(dims)-1

    def forward(self, x):
        sa, sb = [], []
        za, zb = x, x
        for i, (la, lb) in enumerate(zip(self.a, self.b)):
            za = la(za); zb = lb(zb)
            if i < self.depth-1:
                za = torch.tanh(za); zb = torch.tanh(zb)
                sa.append(za); sb.append(zb)
        return za, zb, sa, sb


def load_dataset(name, seed):
    data = DATASETS[name]()
    X = np.asarray(data.data, dtype=np.float32)
    y = np.asarray(data.target, dtype=np.int64)
    ids = np.arange(len(y))
    train_ids, test_ids = train_test_split(ids, test_size=0.25, random_state=seed, stratify=y)
    sc = StandardScaler()
    Xtrain = sc.fit_transform(X[train_ids]).astype(np.float32)
    Xtest = sc.transform(X[test_ids]).astype(np.float32)
    # Clamp extreme per-feature standardized values for numerical stability (train split only fitted)
    # No clamping: preserve the actual standardized data distribution.
    return (torch.from_numpy(Xtrain), torch.from_numpy(y[train_ids]),
            torch.from_numpy(Xtest), torch.from_numpy(y[test_ids]), len(np.unique(y)))


def compute_losses(outputs, y, alpha):
    za, zb, sa, sb = outputs
    task = 0.5*(F.cross_entropy(za,y)+F.cross_entropy(zb,y))
    align = [0.5*((ha-hb)**2).mean() for ha,hb in zip(sa,sb)]
    return task, align


def train_step(net, x, y, optimizer, mode, alpha):
    optimizer.zero_grad(set_to_none=True)
    outputs = net(x)
    task, aligns = compute_losses(outputs, y, alpha)
    if mode == 'bp_task':
        task.backward()
    elif mode == 'bp_joint':
        (task + alpha*sum(aligns)).backward()
    elif mode == 'local':
        # Layer i sees ONLY L_i and L_(i+1). L_N is supervised loss for both branches.
        # The exact same parameters and pre-update activations are used across all layers.
        for i in range(net.depth):
            if i == net.depth-1:  # output layer
                obj = task
            elif i == net.depth-2:  # last hidden layer
                obj = alpha*aligns[i] + task
            else:
                obj = alpha*(aligns[i]+aligns[i+1])
            layer_params = tuple(net.a[i].parameters()) + tuple(net.b[i].parameters())
            local_grads = torch.autograd.grad(obj, layer_params, retain_graph=(i<net.depth-1))
            for p, g in zip(layer_params, local_grads):
                p.grad = g.detach()
    else:
        raise ValueError(mode)
    optimizer.step()
    return float(task.detach())


@torch.no_grad()
def evaluate(net, X, y):
    outa, outb, hs_a, hs_b = net(X)
    task = 0.5*(F.cross_entropy(outa,y)+F.cross_entropy(outb,y))
    align = [float(0.5*((a-b)**2).mean()) for a,b in zip(hs_a,hs_b)]
    hidden_power = [float(0.5*(a.square().mean()+b.square().mean())) for a,b in zip(hs_a,hs_b)]
    hidden_var = [float(0.5*(a.var(0,unbiased=False).mean()+b.var(0,unbiased=False).mean())) for a,b in zip(hs_a,hs_b)]
    return {
        'task_loss': float(task),
        'acc_a': float((outa.argmax(-1)==y).float().mean()),
        'acc_b': float((outb.argmax(-1)==y).float().mean()),
        'acc_mean': float(0.5*((outa.argmax(-1)==y).float().mean()+(outb.argmax(-1)==y).float().mean())),
        'acc_ensemble': float(((outa+outb).argmax(-1)==y).float().mean()),
        **{f'align_{i+1}':v for i,v in enumerate(align)},
        **{f'power_{i+1}':v for i,v in enumerate(hidden_power)},
        **{f'variance_{i+1}':v for i,v in enumerate(hidden_var)}
    }


def run_one(args, dataset, mode, alpha, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    Xtr, ytr, Xte, yte, nc = load_dataset(dataset, seed)
    hidden = (args.hidden,)*args.nhidden
    net = TwoBranchNet(Xtr.shape[1], nc, hidden)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr) if args.optim == 'adam' else torch.optim.SGD(net.parameters(), lr=args.lr)
    stats = []
    t0 = time.perf_counter()
    eval_epochs = sorted(set([0,1,2,5,10,20,40,60,80,args.epochs]+list(range(0,args.epochs+1,args.report_every))))
    for epoch in range(args.epochs+1):
        if epoch in eval_epochs:
            tr = evaluate(net,Xtr,ytr)
            te = evaluate(net,Xte,yte)
            stats.append({'dataset':dataset,'mode':mode,'alpha':alpha,'seed':seed,'epoch':epoch,
                          'train_acc':tr['acc_mean'],'train_task_loss':tr['task_loss'],
                          'test_acc':te['acc_mean'],'test_acc_ensemble':te['acc_ensemble'],
                          'test_task_loss':te['task_loss'],'wall_seconds':time.perf_counter()-t0,
                          **{k:tr[k] for k in tr if k.startswith(('align_','power_','variance_'))}})
        if epoch == args.epochs: break
        rng = np.random.default_rng(seed*100000 + epoch)
        shuf = rng.permutation(len(Xtr))
        for ids in np.array_split(shuf, int(np.ceil(len(shuf)/args.batch_size))):
            train_step(net,Xtr[ids],ytr[ids],opt,mode,alpha)
    return stats


def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--epochs',type=int,default=100)
    pa.add_argument('--batch-size',type=int,default=128)
    pa.add_argument('--hidden',type=int,default=64)
    pa.add_argument('--nhidden',type=int,default=3)
    pa.add_argument('--lr',type=float,default=0.001)
    pa.add_argument('--optim',choices=['adam','sgd'],default='adam')
    pa.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    pa.add_argument('--datasets',nargs='+',default=['digits','breast_cancer'])
    pa.add_argument('--methods',nargs='+',default=['bp_task','bp_joint','local'])
    pa.add_argument('--alphas',type=float,nargs='+',default=[1.0])
    pa.add_argument('--report-every',type=int,default=10)
    pa.add_argument('--outdir',default='results')
    args=pa.parse_args()
    torch.set_num_threads(1)
    outdir=Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    allrows=[]
    t0=time.perf_counter()
    for dataset in args.datasets:
        for seed in args.seeds:
            for mode in args.methods:
                alpha_candidates=args.alphas if mode!='bp_task' else [0]
                for alpha in alpha_candidates:
                    rows=run_one(args,dataset,mode,alpha,seed)
                    allrows.extend(rows)
                    last=rows[-1]
                    print(f"{dataset:14} seed={seed} {mode:9} alpha={alpha:g} final train={last['train_acc']:.3f} test={last['test_acc']:.3f} task={last['test_task_loss']:.3f} power1={last['power_1']:.4f} sec={last['wall_seconds']:.1f}",flush=True)
                    pd.DataFrame(allrows).to_csv(outdir/'all_curves.csv',index=False)
    data=pd.DataFrame(allrows)
    data.to_csv(outdir/'all_curves.csv',index=False)
    finals=data[data.epoch==args.epochs]
    finals.to_csv(outdir/'final_runs.csv',index=False)
    summary=finals.groupby(['dataset','mode','alpha'],as_index=False).agg(
        test_acc_mean=('test_acc','mean'),test_acc_std=('test_acc','std'),
        ensemble_acc_mean=('test_acc_ensemble','mean'),
        test_loss_mean=('test_task_loss','mean'),
        train_acc_mean=('train_acc','mean'),
        hidden_var1_mean=('variance_1','mean'),
        hidden_power1_mean=('power_1','mean'),
        sec_mean=('wall_seconds','mean'))
    summary.to_csv(outdir/'summary.csv',index=False)
    with open(outdir/'config.json','w') as fh: json.dump(vars(args),fh,indent=2)
    print('\n=== Summary ===\n', summary.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('time total',time.perf_counter()-t0)

if __name__=='__main__':main()

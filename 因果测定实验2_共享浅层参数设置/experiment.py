#!/usr/bin/env python3
"""Counterfactual boundary-supervision experiment for 49-hidden-layer delayed Event.

One shallow (layers 0..23), two simultaneous upper learners:
N (no alignment), A (alignment on upper layers 24..48 only).
They use the SAME shallow tensors and input batch. Each upper learner gets its
own one-tick-delayed task packet, and its own local alignment, output head SGD.
The shallow prefix gets exactly ONE task gradient, decoded from either N or A
at the postactivation boundary h24 (and z24 for the two branches).

The no-shallow-alignment property makes the comparison a direct intervention on
that historical delta packet, not on the shallow local loss. Source N/A reproduces
the source trajectory in shared_shallow.py (and the standalone Event learner).
"""
from __future__ import annotations
import os,sys,math,time,random,copy,argparse,json
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import study
ref=study.ref
H=49;CUT=24;LR=.05

@torch.no_grad()
def same_lower(models):
    p=models['N'];q=models['A']
    return max((u-v).abs().max().item() for a,b in ((p.a,q.a),(p.b,q.b)) for u,v in zip(a.W[:CUT]+a.b[:CUT],b.W[:CUT]+b.b[:CUT]))

@torch.no_grad()
def install_shallow_sharing(models):
    # use identical objects; one in-place update changes both models' prefix
    for bn in ('a','b'):
        p=getattr(models['N'],bn);q=getattr(models['A'],bn)
        for j in range(CUT):
            q.W[j]=p.W[j];q.b[j]=p.b[j]

@torch.no_grad()
def boundary_packet(model,old_acts,old_output):
    """Construct δ at postactivation h24 from output errors, using CURRENT upper W.
    Returns two branch δ24 and task grads of upper hidden j=24..48.
    For j=24, the next multiplication by W[24] is the boundary signal.
    """
    deep=[[],[]];d24=[]
    for k,(br,acts) in enumerate(zip((model.a,model.b),old_acts)):
        d=old_output[k];gr=[None]*H
        for j in range(H-1,CUT-1,-1):
            d=(d@br.W[j+1])*(1-acts[j+1].square())
            gr[j]=(d.T@acts[j]/len(d),d.mean(0))
        d24.append(d@br.W[CUT]) # dR/d h24, post-Tanh coordinate
        deep[k]=gr
    return d24,deep

@torch.no_grad()
def shallow_grads(prefix_model,old_acts,d24):
    res=[]
    for br,acts,delta in zip((prefix_model.a,prefix_model.b),old_acts,d24):
        gr=[None]*CUT
        for j in range(CUT-1,-1,-1):
            d=delta*(1-acts[j+1].square()) if j==CUT-1 else (d@br.W[j+1])*(1-acts[j+1].square())
            gr[j]=(d.T@acts[j]/len(d),d.mean(0))
        res.append(gr)
    return res

@torch.no_grad()
def local_upper(model,acts,alpha):
    # reference InstrumentedEvent local rule. Only upper weights get align update.
    if alpha==0:return [None,None]
    aa,bb=acts
    ownA=[alpha*(aa[j+1]-bb[j+1])/aa[j+1].shape[1] for j in range(CUT,H)]
    ownB=[-v for v in ownA]
    result=[]
    for br,as_,own in ((model.a,aa,ownA),(model.b,bb,ownB)):
        dgr=[None]*H
        for j in range(CUT,H):
            d=own[j-CUT].clone()
            if j<H-1:
                # next local source even if current parameter isn't at that source
                d+=(own[j-CUT+1]*(1-as_[j+2].square()))@br.W[j+1]
            d=d*(1-as_[j+1].square())
            dgr[j]=(d.T@as_[j]/len(d),d.mean(0))
        result.append(dgr)
    return result

@torch.no_grad()
def apply_one(br,j,grad,lr):
    if grad is not None:
        br.W[j]-=lr*grad[0];br.b[j]-=lr*grad[1]

@torch.no_grad()
def pair_metrics(A,B):
    dot=na=nb=0.
    for xa,xb in zip(A,B):
        dot+=float((xa*xb).sum());na+=float((xa*xa).sum());nb+=float((xb*xb).sum())
    return dot/math.sqrt(max(na*nb,1e-30)),math.sqrt(na),math.sqrt(nb)

@torch.no_grad()
def flat_grads(gs):
    return [t for br in gs for pair in br for t in pair]

@torch.no_grad()
def current_shallow_oracle(model,x,y):
    as_=model.fwd(x)
    output=[ref.output_delta(acts[-1],y) for acts in as_]
    d24,_=boundary_packet(model,as_,output)
    return shallow_grads(model,as_,d24)

@torch.no_grad()
def step(models,packets,x,y,source,lr,step_idx,match_norm=False,probe=False):
    assert source in ('N','A')
    # all forward, stale propagation, current local and output gradients BEFORE any updates
    cur={};pack_new={};historical={};d24s={};align={}
    for tag in ('N','A'):
        net=models[tag]
        acts=net.fwd(x)
        o=[ref.output_delta(z[-1],y) for z in acts]
        cur[tag]=(acts,o)
        # Output packet used next step: activation tensors from pre-update model.
        pack_new[tag]=(acts,o)
        align[tag]=local_upper(net,acts,1. if tag=='A' else 0.)
        if packets[tag] is not None:
            d24,historical[tag]=boundary_packet(net,packets[tag][0],packets[tag][1])
            d24s[tag]=d24
        else:
            historical[tag]=[None,None]
    notes={}
    if packets['N'] is not None:
        # pre-step historical shallow representation is exactly shared between upper networks
        for k in range(2):
            mismatch=(packets['N'][0][k][CUT]-packets['A'][0][k][CUT]).abs().max().item()
            assert mismatch<1e-7,mismatch
        oldacts=packets['N'][0]
        sig=d24s[source]
        if match_norm and source=='A':
            # Match per-branch packet Frobenius norm to the N packet (preserve A direction)
            sig=[s*(n.norm()/s.norm().clamp_min(1e-20)) for s,n in zip(d24s['A'],d24s['N'])]
        sh=shallow_grads(models['N'],oldacts,sig)
        if probe:
            bcos,bna,bnn=pair_metrics(d24s['A'],d24s['N'])
            gradA=shallow_grads(models['N'],oldacts,d24s['A'])
            gradN=shallow_grads(models['N'],oldacts,d24s['N'])
            gcos,gna,gnn=pair_metrics(flat_grads(gradA),flat_grads(gradN))
            # Current gradient for SAME historical batch but using current model parameters.
            # Probed separately against each current head's own objective.
            oldx,oldy=packets['N'][2]
            oracleA=current_shallow_oracle(models['A'],oldx,oldy)
            oracleN=current_shallow_oracle(models['N'],oldx,oldy)
            fA=flat_grads(gradA); fN=flat_grads(gradN)
            cAA,_,_=pair_metrics(fA,flat_grads(oracleA))
            cNN,_,_=pair_metrics(fN,flat_grads(oracleN))
            cAN,_,_=pair_metrics(fA,flat_grads(oracleN))
            cNA,_,_=pair_metrics(fN,flat_grads(oracleA))
            notes=dict(tick=step_idx,source=source,match_norm=int(match_norm),d24_cos=bcos,d24_A_norm=bna,d24_N_norm=bnn,
                shallow_gradient_cos=gcos,shallow_A_norm=gna,shallow_N_norm=gnn,
                cos_A_to_oracle_A=cAA,cos_N_to_oracle_N=cNN,cos_A_to_oracle_N=cAN,cos_N_to_oracle_A=cNA)
        for k,br in enumerate((models['N'].a,models['N'].b)):
            for j in range(CUT):apply_one(br,j,sh[k][j],lr)
    for tag in ('N','A'):
        net=models[tag];acts,od=cur[tag]
        for k,br in enumerate((net.a,net.b)):
            for j in range(CUT,H):
                g=historical[tag][k][j] if packets[tag] is not None else None
                a=align[tag][k][j] if tag=='A' else None
                if a is not None and g is not None:g=(g[0]+a[0],g[1]+a[1])
                elif a is not None:g=a
                apply_one(br,j,g,lr)
            apply_one(br,H,(od[k].T@acts[k][H]/len(y),od[k].mean(0)),lr)
    assert same_lower(models)==0
    # Store raw x,y so oracle can recompute same historical batch.
    return {tag:(pack_new[tag][0],pack_new[tag][1],(x,y)) for tag in ('N','A')},notes

@torch.no_grad()
def run(seed,source,epochs=25,lr=.05,match_norm=False,probe_interval=90,verbose=True):
    torch.set_num_threads(1)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,Xte,yte=ref.data(seed)
    prototype=ref.Net(Xtr.shape[1],H)
    nets={'N':prototype,'A':copy.deepcopy(prototype)}
    install_shallow_sharing(nets)
    packets={'N':None,'A':None};rows=[];probes=[];t=0;start=time.perf_counter()
    for ep in range(epochs+1):
        if ep in (0,1,2,3,5,10,15,20,25,epochs):
            for tag in ('N','A'):
                tr=ref.evaluate(nets[tag],Xtr,ytr);te=ref.evaluate(nets[tag],Xte,yte)
                rows.append(dict(seed=seed,source=source,match_norm=int(match_norm),model=tag,epoch=ep,
                    train_acc=tr['acc'],test_acc=te['acc'],train_ce=tr['loss'],test_ce=te['loss'],
                    deep_branch_disagreement=te['align_last'],elapsed=time.perf_counter()-start))
        if ep==epochs:break
        ids=np.random.default_rng(seed*100000+ep).permutation(len(ytr))
        for ix in np.array_split(ids,math.ceil(len(ytr)/32)):
            x,y=Xtr[ix],ytr[ix]
            packets,probe=step(nets,packets,x,y,source,lr,t,match_norm,probe=(t%probe_interval==1))
            if probe:probes.append(dict(seed=seed,epoch=ep,**probe))
            t+=1
        if verbose:print('epoch',seed,source,'norm' if match_norm else 'raw',ep+1,'accN',round(ref.evaluate(nets['N'],Xte,yte)['acc']*100,2),'accA',round(ref.evaluate(nets['A'],Xte,yte)['acc']*100,2), 'sec',round(time.perf_counter()-start,1),flush=True)
    return pd.DataFrame(rows),pd.DataFrame(probes),nets

@torch.no_grad()
def audit_against_reference():
    torch.set_num_threads(1)
    for source in ('N','A'):
        torch.manual_seed(11)
        proto=ref.Net(64,H)
        models={'N':proto,'A':copy.deepcopy(proto)}
        install_shallow_sharing(models)
        torch.manual_seed(11)
        refnet=ref.Net(64,H)
        from study import mech
        engine=mech.InstrumentedEvent(H,LR,0. if source=='N' else 1.,'current','none' if source=='N' else 'deep_only')
        packets={'N':None,'A':None}
        for t in range(12):
            rng=np.random.default_rng(122+t);x=torch.tensor(rng.normal(size=(19,64)),dtype=torch.float32);y=torch.tensor(rng.integers(10,size=19),dtype=torch.int64)
            packets,_=step(models,packets,x,y,source,LR,t)
            engine.capture(refnet,x,y);engine.step(refnet,x,y,t)
            p=models[source]
            diff=max((u-v).abs().max().item() for aa,bb in ((p.a,refnet.a),(p.b,refnet.b)) for u,v in zip(aa.W+aa.b,bb.W+bb.b))
            if diff>1e-6:raise AssertionError(f'audit failed {source} t={t} diff={diff}')
        print('AUDIT PASS',source,'max_diff',diff,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--audit',action='store_true');ap.add_argument('--seeds',nargs='+',type=int,default=[11,22,33]);ap.add_argument('--sources',nargs='+',default=['N','A']);ap.add_argument('--epochs',type=int,default=25);ap.add_argument('--lr',type=float,default=.05);ap.add_argument('--norm-match',action='store_true');ap.add_argument('--out',default=str(ROOT));ap.add_argument('--probes-every',type=int,default=90)
    args=ap.parse_args();root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    if args.audit:audit_against_reference();sys.exit(0)
    for seed in args.seeds:
        for source in args.sources:
            start=time.perf_counter()
            ep,probe,_=run(seed,source,args.epochs,args.lr,match_norm=args.norm_match,probe_interval=args.probes_every,verbose=False)
            suffix='_norm_match' if args.norm_match else ''
            for data,name in ((ep,'epochs'),(probe,'probes')):
                path=root/(name+suffix+'.csv')
                data.to_csv(path,mode='a',index=False,header=not path.exists())
            print('DONE',seed,source,'norm',args.norm_match,'acc',[(z.model,round(z.test_acc*100,2)) for z in ep[ep.epoch==args.epochs].itertuples()], 'probe_n',len(probe),'sec',round(time.perf_counter()-start,1),flush=True)

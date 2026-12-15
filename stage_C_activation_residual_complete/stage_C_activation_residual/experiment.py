#!/usr/bin/env python3
"""Stage C: matched activation/residual ablation for two-branch Event.
Historical minibatch supervision arrives after distributed delay, current local
alignment is applied to each hidden block. CPU serial schedule, not parallel.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import torch, torch.nn.functional as F
import numpy as np, math, csv, json, time, argparse, random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parent
DATA_SEED=20261201
RECORD={0,1,2,5,10,15,20,25,30,35,40,50,60}
ACTS=('tanh','relu','gelu','silu','leaky_relu')

def data(seed=DATA_SEED):
    d=load_digits(); X=np.asarray(d.data,dtype=np.float32); y=np.asarray(d.target,dtype=np.int64)
    tr,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
    sc=StandardScaler()
    return (torch.from_numpy(sc.fit_transform(X[tr]).astype(np.float32)),torch.from_numpy(y[tr]),
            torch.from_numpy(sc.transform(X[te]).astype(np.float32)),torch.from_numpy(y[te]))

def af(x,kind):
    if kind=='tanh':return torch.tanh(x)
    if kind=='relu':return F.relu(x)
    if kind=='gelu':return F.gelu(x)
    if kind=='silu':return F.silu(x)
    if kind=='leaky_relu':return F.leaky_relu(x,negative_slope=.1)
    raise ValueError(kind)

def df(x,kind):
    if kind=='tanh':return 1-torch.tanh(x).square()
    if kind=='relu':return (x>0).to(x.dtype)
    if kind=='gelu':return .5*(1+torch.erf(x/math.sqrt(2)))+x*torch.exp(-.5*x.square())/math.sqrt(2*math.pi)
    if kind=='silu':
        s=torch.sigmoid(x)
        return s*(1+x*(1-s))
    if kind=='leaky_relu':return torch.where(x>0,torch.ones_like(x),torch.full_like(x,.1))
    raise ValueError(kind)

class Branch:
    def __init__(self,sizes,act='tanh',res_scale=0.,init='xavier'):
        self.W=[];self.b=[];self.act=act;self.res_scale=res_scale
        for i,(di,do) in enumerate(zip(sizes[:-1],sizes[1:])):
            if init=='he' and i<len(sizes)-2:
                lim=math.sqrt(6/di)
            else:
                lim=math.sqrt(6/(di+do))
            self.W.append((torch.rand(do,di)*2-1)*lim)
            self.b.append(torch.zeros(do))
    def fwd(self,x):
        aa=[x];pres=[]
        H=len(self.W)-1
        for j,(w,b) in enumerate(zip(self.W,self.b)):
            pre=aa[-1]@w.T+b
            if j<H:
                h=af(pre,self.act)
                if self.res_scale: h=aa[-1]+self.res_scale*h
                pres.append(pre)
            else:h=pre
            aa.append(h)
        return aa,pres
    def deriv(self,pre):return df(pre,self.act)*(self.res_scale if self.res_scale else 1.)

class Net:
    def __init__(self,d,H,act='tanh',res=False,init='xavier',res_alpha=None):
        self.H=H;self.act=act;self.res=res;self.scale=(float(res_alpha) if res_alpha is not None else 1/math.sqrt(H)) if res else 0.
        self.a=Branch([d]+[64]*H+[10],act,self.scale,init)
        self.b=Branch([d]+[64]*H+[10],act,self.scale,init)
    def fwd(self,x):return self.a.fwd(x),self.b.fwd(x)

def output_delta(logits,y):
    d=F.softmax(logits,dim=1).clone()
    d[torch.arange(len(y)),y]-=1
    return .5*d

def metrics(net,X,y):
    with torch.no_grad():
        aa,_=net.a.fwd(X);bb,_=net.b.fwd(X)
        return dict(acc=.5*(((aa[-1].argmax(-1)==y).float().mean().item())+((bb[-1].argmax(-1)==y).float().mean().item())),
                    ce=.5*(F.cross_entropy(aa[-1],y)+F.cross_entropy(bb[-1],y)).item(),
                    align=.5*(aa[net.H]-bb[net.H]).square().mean().item())

@torch.no_grad()
def bp(net,x,y,lr):
    B=len(y);H=net.H
    aa,ap=net.a.fwd(x);bb,bp_=net.b.fwd(x)
    ds=[]
    for br,acts,pres in ((net.a,aa,ap),(net.b,bb,bp_)):
        delta=output_delta(acts[-1],y)
        dsbr=[None]*(H+1);dsbr[H]=delta
        dpost=None
        for j in range(H-1,-1,-1):
            dh=dsbr[j+1]@br.W[j+1]
            if br.res_scale and dpost is not None:dh=dh+dpost
            dpost=dh
            dsbr[j]=dh*br.deriv(pres[j])
        ds.append(dsbr)
    for br,acts,deltas in ((net.a,aa,ds[0]),(net.b,bb,ds[1])):
        for j in range(H+1):
            br.W[j]-=lr*(deltas[j].T@acts[j]/B)
            br.b[j]-=lr*deltas[j].mean(0)

class Relay:
    def __init__(self,H,lr,alpha,delay,res=False):
        self.H=H;self.lr=lr;self.alpha=alpha;self.delay=delay;self.res=res
        groups=np.array_split(np.arange(H-1,-1,-1),delay)
        self.groups=[[int(z) for z in g] for g in groups]
        self.boundaries=frozenset(int(g[-1]) for g in groups[:-1])
        self.hist=[{} for _ in range(H)]
        # packet: due, source tick, start layer, previous pre-δa,b, previous post-δa,b
        self.packets=[]
        self.max_packet=0
    def lags(self):
        lag=1;d={}
        for j in range(self.H-1,-1,-1):
            d[j]=lag
            if j in self.boundaries:lag+=1
        return d
    @torch.no_grad()
    def step(self,net,x,y,t):
        H=self.H;B=len(y);lr=self.lr;alpha=self.alpha
        aa,ap=net.a.fwd(x);bb,bp_=net.b.fwd(x)
        delta_a=output_delta(aa[-1],y);delta_b=output_delta(bb[-1],y)
        for j in range(H):
            self.hist[j][t]=(aa[j].clone(),ap[j].clone(),bb[j].clone(),bp_[j].clone())
        own_a=[alpha*(aa[j+1]-bb[j+1])/aa[j+1].shape[1] for j in range(H)]
        own_b=[-z for z in own_a]
        loc_a=[];loc_b=[]
        for j in range(H):
            local_a=own_a[j].clone();local_b=own_b[j].clone()
            if j<H-1:
                local_a+=(own_a[j+1]*net.a.deriv(ap[j+1]))@net.a.W[j+1]
                local_b+=(own_b[j+1]*net.b.deriv(bp_[j+1]))@net.b.W[j+1]
                if self.res:
                    local_a+=own_a[j+1];local_b+=own_b[j+1]
            loc_a.append(local_a*net.a.deriv(ap[j]))
            loc_b.append(local_b*net.b.deriv(bp_[j]))
        task_a=[None]*H;task_b=[None]*H;hist_a=[None]*H;hist_b=[None]*H
        outgoing=[]
        for due,s,start,prev_pre_a,prev_pre_b,prev_post_a,prev_post_b in self.packets:
            if due>t:
                outgoing.append((due,s,start,prev_pre_a,prev_pre_b,prev_post_a,prev_post_b))
                continue
            j=start
            while j>=0:
                input_a,pre_a,input_b,pre_b=self.hist[j].pop(s)
                dp_a=prev_pre_a@net.a.W[j+1]
                dp_b=prev_pre_b@net.b.W[j+1]
                if self.res and prev_post_a is not None:
                    dp_a=dp_a+prev_post_a; dp_b=dp_b+prev_post_b
                d_a=dp_a*net.a.deriv(pre_a); d_b=dp_b*net.b.deriv(pre_b)
                assert task_a[j] is None,(j,s,t)
                task_a[j]=d_a;task_b[j]=d_b;hist_a[j]=input_a;hist_b[j]=input_b
                prev_pre_a,prev_pre_b,prev_post_a,prev_post_b=d_a,d_b,dp_a,dp_b
                if j in self.boundaries:
                    outgoing.append((t+1,s,j-1,prev_pre_a,prev_pre_b,prev_post_a,prev_post_b))
                    break
                j-=1
        outgoing.append((t+1,t,H-1,delta_a,delta_b,None,None))
        self.packets=outgoing
        self.max_packet=max(len(outgoing),self.max_packet)
        for j in range(H+1):
            if j==H:
                for br,delta,acts in ((net.a,delta_a,aa[H]),(net.b,delta_b,bb[H])):
                    br.W[j]-=lr*(delta.T@acts/B)
                    br.b[j]-=lr*delta.mean(0)
            else:
                for br,dlocal,acts,dtask,hacts in ((net.a,loc_a[j],aa[j],task_a[j],hist_a[j]),(net.b,loc_b[j],bb[j],task_b[j],hist_b[j])):
                    g=dlocal.T@acts/B; bias=dlocal.mean(0)
                    if dtask is not None:
                        g+=dtask.T@hacts/len(dtask)
                        bias+=dtask.mean(0)
                    br.W[j]-=lr*g
                    br.b[j]-=lr*bias

def config_name(c):
    return f"{c['phase']}_{c['act']}_{c['init']}_{'res' if c['res'] else 'plain'}_h{c['H']}_lr{c['lr']:.4f}_seed{c['seed']}_d{c['delay']}_a{c['alpha']:.2f}_ep{c['epochs']}"

def train(c):
    torch.set_num_threads(1)
    s=c['seed'];random.seed(s);np.random.seed(s);torch.manual_seed(s)
    Xtr,ytr,Xte,yte=data()
    net=Net(Xtr.shape[1],c['H'],c['act'],c['res'],c['init'])
    relay=Relay(c['H'],c['lr'],c['alpha'],c['delay'],c['res']) if c['delay'] else None
    steps=0;rows=[];reason='completed';t0=time.perf_counter()
    for epoch in range(c['epochs']+1):
        if epoch in RECORD or epoch==c['epochs']:
            tr=metrics(net,Xtr,ytr);te=metrics(net,Xte,yte)
            rows.append(dict(epoch=epoch,steps=steps,test_acc=te['acc'],train_acc=tr['acc'],test_ce=te['ce'],train_ce=tr['ce'],last_align=tr['align']))
            if not all(math.isfinite(v) for v in (te['ce'],tr['ce'])):
                reason='nonfinite';break
        if epoch==c['epochs']:break
        indices=np.random.default_rng((s+54321)*100000+epoch).permutation(len(ytr))
        for chunk in np.array_split(indices,math.ceil(len(ytr)/32)):
            ix=torch.from_numpy(chunk.copy()).long()
            if relay is None:bp(net,Xtr[ix],ytr[ix],c['lr'])
            else:relay.step(net,Xtr[ix],ytr[ix],steps)
            steps+=1
            if not all(torch.isfinite(br.W[-1]).all().item() for br in (net.a,net.b)):
                reason='nonfinite';break
        if reason!='completed':break
    result=dict(**c,**rows[-1],reason=reason,runtime_sec=time.perf_counter()-t0,max_packet=relay.max_packet if relay else 0)
    return {'config':c,'final':result,'curves':rows}

def audit():
    import sys
    sys.path.insert(0,str(ROOT/'reference4') if (ROOT/'reference4'/'run.py').exists() else str(ROOT.parent/'local_learning_experiment4'))
    import run as old
    import importlib.util
    src=(ROOT/'referenceB'/'experiment.py') if (ROOT/'referenceB'/'experiment.py').exists() else (ROOT.parent/'stage_B_depth_delay'/'experiment.py')
    spec=importlib.util.spec_from_file_location('stageb',src); sb=importlib.util.module_from_spec(spec);spec.loader.exec_module(sb)
    torch.set_num_threads(1)
    for H in (13,25):
      for delay in (1,4):
       for alpha in (0.,1.):
        torch.manual_seed(11);orig=old.Net(64,H)
        torch.manual_seed(11);new=Net(64,H)
        r0=sb.UniformRelay(H,.027,alpha,delay)
        r1=Relay(H,.027,alpha,delay)
        rng=np.random.default_rng(202)
        for t in range(12):
            x=torch.from_numpy(rng.normal(size=(12,64)).astype(np.float32));y=torch.from_numpy(rng.integers(0,10,size=12)).long()
            r0.step(orig,x,y,t);r1.step(new,x,y,t)
        diff=max((w-z).abs().max().item() for x,y in ((orig.a,new.a),(orig.b,new.b)) for w,z in zip(x.W+x.b,y.W+y.b))
        assert diff<=1e-6,(H,delay,alpha,diff)
        print('AUDIT legacy Event',H,delay,alpha,diff,flush=True)
    # Backprop gradients versus autograd for plain + residual and multiple nonlinearities.
    for H in (3,):
     for act in ('tanh','relu','gelu','silu'):
      for residual in (False,True):
       torch.manual_seed(4);n=Net(64,H,act,residual,init='xavier')
       x=torch.randn(7,64);y=torch.randint(0,10,(7,))
       weights=[w.detach().clone().requires_grad_(True) for w in n.a.W]
       biases=[b.detach().clone().requires_grad_(True) for b in n.a.b]
       ha=x
       for j in range(H):
        pre=ha@weights[j].T+biases[j]
        ha=ha+n.scale*af(pre,act) if residual else af(pre,act)
       logits=ha@weights[-1].T+biases[-1]
       loss=.5*F.cross_entropy(logits,y)
       grads=torch.autograd.grad(loss,weights+biases)
       # one SGD step should exactly match autograd (split branches)
       oldw=[w.clone() for w in n.a.W];oldb=[b.clone() for b in n.a.b]
       bp(n,x,y,.012)
       err=max([((w-v)/.012-g).abs().max().item() for w,v,g in zip(oldw,n.a.W,grads[:H+1])]+[((w-v)/.012-g).abs().max().item() for w,v,g in zip(oldb,n.a.b,grads[H+1:])])
       assert err<.00025,(act,residual,err)
       print('AUDIT bp autograd',act,residual,err,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--audit',action='store_true')
    ap.add_argument('--phase',default='activation')
    ap.add_argument('--activations',nargs='+',default=['tanh','relu','gelu','silu'])
    ap.add_argument('--inits',nargs='+',default=['xavier'])
    ap.add_argument('--depths',nargs='+',type=int,default=[25])
    ap.add_argument('--lrs',nargs='+',type=float,default=[.05,.075,.10,.15])
    ap.add_argument('--seeds',nargs='+',type=int,default=[11,22,33,101,102])
    ap.add_argument('--delays',nargs='+',type=int,default=[1,4])
    ap.add_argument('--alphas',nargs='+',type=float,default=[0.,1.])
    ap.add_argument('--epochs',type=int,default=25)
    ap.add_argument('--residual',action='store_true')
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    if args.audit:audit();return
    configs=[]
    for act in args.activations:
     for init in args.inits:
      for H in args.depths:
       for lr in args.lrs:
        for seed in args.seeds:
         common=dict(phase=args.phase,act=act,init=init,res=args.residual,H=H,lr=lr,seed=seed,epochs=args.epochs)
         configs.append(dict(common,delay=0,alpha=0.))
         for delay in args.delays:
          for alpha in args.alphas:
           configs.append(dict(common,delay=delay,alpha=alpha))
    od=ROOT/'runs';od.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for c in configs:
        path=od/(config_name(c)+'.json')
        if not path.exists():jobs.append((c,path))
    print('START todo',len(jobs),'of',len(configs),'workers',args.workers,flush=True)
    start=time.perf_counter();errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(train,c):path for c,path in jobs}
        for i,f in enumerate(as_completed(futures),1):
            path=futures[f]
            try:
                obj=f.result()
                temp=path.with_suffix('.tmp')
                temp.write_text(json.dumps(obj,allow_nan=False),encoding='utf8')
                temp.replace(path)
                if i%5==0 or i==len(jobs):
                    q=obj['final'];print(f"DONE {i}/{len(jobs)} {q['act']} {'res' if q['res'] else ''} H{q['H']} lr{q['lr']} d{q['delay']} a{q['alpha']} acc{q['test_acc']:.3f} t{time.perf_counter()-start:.1f}s",flush=True)
            except Exception as e:
                errors.append((str(path),str(e)))
                print('ERROR',path,str(e),flush=True)
    if errors:raise RuntimeError(errors)
    print('FINISHED',len(jobs),'jobs elapsed',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()

"""Gradient and compressed-history correctness checks for experiment 4."""
from pathlib import Path
import sys, json
import torch
import torch.nn.functional as F
from run import Net, baseline_step, run

def gradient_autograd_check():
    torch.manual_seed(101)
    net=Net(5,3,width=7,classes=3)
    x=torch.randn(6,5);y=torch.tensor([0,1,2,0,2,1])
    # BP-Joint manual SGD versus torch autograd objective.
    step=1.e-3
    p=[]
    for br in [net.a,net.b]:
        p.append(([w.clone().requires_grad_() for w in br.W],
                  [b.clone().requires_grad_() for b in br.b]))
    def forward(par):
        ws,bs=par;acts=[x]
        for i,(w,b) in enumerate(zip(ws,bs)):
            z=acts[-1]@w.T+b
            acts.append(torch.tanh(z) if i<len(ws)-1 else z)
        return acts
    A=forward(p[0]);B=forward(p[1]);H=3
    loss=.5*(F.cross_entropy(A[-1],y)+F.cross_entropy(B[-1],y))
    loss+=sum(.5*(A[i]-B[i]).square().mean() for i in range(1,H+1))
    weights=[v for br in p for ab in br for v in ab]
    loss.backward()
    expected=[v.detach()-step*v.grad for v in weights]
    baseline_step(net,x,y,step,1.,'bp_joint')
    got=[v for br in [net.a,net.b] for lst in [br.W,br.b] for v in lst]
    return max(float((a-b).abs().max()) for a,b in zip(expected,got))

def snapshots_logs():
    samples={}
    for H in [5,9,13]:
        a=[]
        for met in ['block4_snapshot','block4_log']:
            _,st,n=run(seed=11,depth=H,method=met,epochs=5)
            a.append((st,n))
        diffs=[]
        for br in ['a','b']:
            for arr in ['W','b']:
                left=getattr(getattr(a[0][1],br),arr)
                right=getattr(getattr(a[1][1],br),arr)
                diffs.extend(float((u-v).abs().max()) for u,v in zip(left,right))
        samples[H]=dict(max_parameter_deviation=max(diffs),
                         snapshot_peak_mib=a[0][0]['peak_extra_mib'],
                         log_peak_mib=a[1][0]['peak_extra_mib'])
    return samples

if __name__=='__main__':
    torch.set_num_threads(1)
    audit={'max_abs_bp_joint_vs_autograd':gradient_autograd_check(),
           'exact_lowrank_log_vs_full_snapshot':snapshots_logs()}
    Path(__file__).with_name('audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))
    assert audit['max_abs_bp_joint_vs_autograd']<2.e-6
    assert all(v['max_parameter_deviation']<1.e-5 for v in audit['exact_lowrank_log_vs_full_snapshot'].values())

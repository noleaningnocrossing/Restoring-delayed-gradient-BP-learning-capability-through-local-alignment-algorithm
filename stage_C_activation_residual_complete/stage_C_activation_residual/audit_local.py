#!/usr/bin/env python3
"""Independent autograd audit of residual local alignment's own+next gradient."""
import torch
from experiment import Net,af

torch.set_num_threads(1)
for act in ('tanh','relu','gelu','silu'):
    torch.manual_seed(8);net=Net(64,4,act,True)
    x=torch.randn(9,64)
    aa,ap=net.a.fwd(x);bb,bp=net.b.fwd(x)
    for j in range(4):
        wa=net.a.W[j].clone().requires_grad_(True)
        ba=net.a.b[j].clone().requires_grad_(True)
        wb=net.b.W[j].clone().requires_grad_(True)
        b_b=net.b.b[j].clone().requires_grad_(True)
        ha=aa[j].detach()+net.scale*af(aa[j].detach()@wa.T+ba,act)
        hb=bb[j].detach()+net.scale*af(bb[j].detach()@wb.T+b_b,act)
        loss=.5*(ha-hb).square().mean()
        if j<3:
            ha2=ha+net.scale*af(ha@net.a.W[j+1].T+net.a.b[j+1],act)
            hb2=hb+net.scale*af(hb@net.b.W[j+1].T+net.b.b[j+1],act)
            loss+=.5*(ha2-hb2).square().mean()
        g0,g1=torch.autograd.grad(loss,[wa,wb])
        own=(aa[j+1]-bb[j+1])/64
        dp_a=own.clone();dp_b=-own.clone()
        if j<3:
            own2=(aa[j+2]-bb[j+2])/64
            dp_a+=own2+(own2*net.a.deriv(ap[j+1]))@net.a.W[j+1]
            dp_b+=-own2+(-own2*net.b.deriv(bp[j+1]))@net.b.W[j+1]
        calc0=(dp_a*net.a.deriv(ap[j])).T@aa[j]/len(x)
        calc1=(dp_b*net.b.deriv(bp[j])).T@bb[j]/len(x)
        assert (calc0-g0).abs().max()<1e-6
        assert (calc1-g1).abs().max()<1e-6
    print('PASS',act,'residual local own+next gradients')

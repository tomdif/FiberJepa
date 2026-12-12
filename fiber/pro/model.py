"""Contact-conditioned joint embedding prediction trained only on play RGB and actions.

A free arm displacement is the linear part of the dynamics. The shared
embedding predicts departures from it and the object's motion. The geometry
below describes the visible silhouette in image units, without a force model.
"""
from __future__ import annotations
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def rot(x,r):
    a,b=x.unbind(-1)
    c,s=r.unbind(-1)
    return torch.stack((a*c-b*s,a*s+b*c),-1)


def local(x,r):
    a,b=x.unbind(-1)
    c,s=r.unbind(-1)
    return torch.stack((a*c+b*s,b*c-a*s),-1)


def turn(before,after):
    return before[...,0:1]*after[...,1:2]-before[...,1:2]*after[...,0:1]


def next_state(now,code,u):
    return torch.cat((code,u,now[...,6:8],code[...,:2]-now[...,:2],
                      code[...,2:4]-now[...,2:4],turn(now[...,4:6],code[...,4:6])),-1)


def initial(code):
    return F.pad(code,(0,9))


def point_command(state,point,kernel):
    carry=state[...,6:8]@kernel[1]+state[...,8:10]@kernel[2]
    return (point-state[...,:2]-carry)@kernel[3]


class SurfaceJEPA(nn.Module):
    def __init__(self,width=192,latent=32):
        super().__init__()
        self.cfg=dict(width=width,latent=latent)
        self.register_buffer('kernel',torch.zeros(4,2,2))
        # Approximate extents read from the bar and stem in the image frame.
        self.register_buffer('offset',torch.tensor([[0.,-11.25],[0.,14.99]]))
        self.register_buffer('radius',torch.tensor([[26.25,6.56],[6.56,19.69]]))
        self.register_buffer('rim',torch.tensor([[-26.25,-17.81],[26.25,-17.81],[-26.25,-4.69],
                                                [26.25,-4.69],[-6.56,34.68],[6.56,34.68]]))
        self.register_buffer('freq',torch.tensor([.08,.18,.36]))
        self.encoder=nn.Sequential(nn.Linear(66,96),nn.SiLU(),nn.Linear(96,latent))
        self.update=nn.Sequential(nn.Linear(66+latent+16,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                                  nn.Linear(width,width),nn.SiLU(),nn.Linear(width,5+latent))

    def initialize_kernel(self,k):
        m=torch.as_tensor(k,dtype=torch.float32)
        self.kernel[:3].copy_(m)
        self.kernel[3].copy_(torch.linalg.inv(m[0]))

    def near(self,r):
        a=r[...,None,:]-self.offset
        outside=a.abs()-self.radius
        gap=outside.clamp_min(0.)
        d=(gap.square().sum(-1)+.04).sqrt()-6.56+outside.amax(-1).clamp(max=0.)
        normal=(gap*a.sign())*(gap.square().sum(-1,keepdim=True)+.16).rsqrt()
        f=torch.cat([normal.flatten(-2),d.clamp(-9,15)/8,(3.-d).clamp(0,9)/3.],-1)
        return f,d

    def features(self,x):
        p=x[...,:2]
        b=x[...,2:4]
        t=x[...,4:6]
        r=local(p-b,t)
        contact,d=self.near(r)
        phase=(r[...,None]*self.freq).flatten(-2)
        # Corner-to-background distances and directions in object coordinates.
        corners=b[...,None,:]+rot(self.rim,t[...,None,:])
        q=111.5-corners
        wall=q.sign()*(q.abs()-91.).clamp(0.,24.)
        margin=local(wall,t[...,None,:]).flatten(-2)/20.
        tiny=local(q.sign()*(q.abs()-102.).clamp(0.,12.),t[...,None,:]).flatten(-2)/7.
        bound=111.5-p
        rim=local(bound.sign()*(bound.abs()-82.).clamp(0.,24.),t)
        history=local(x[...,6:14].unflatten(-1,(4,2)),t[...,None,:]).flatten(-2)
        h=torch.cat((history[...,:4],history[...,4:]/12.,x[...,14:15]*4.),-1)
        loc=local(b-111.5,t)
        f=torch.cat((r.clamp(-85,85)/30.,contact,phase.sin(),phase.cos(),margin,tiny,
                     rim/20.,h,loc/100.,t,(p-111.5)/110.,r.norm(dim=-1,keepdim=True)/90.,
                     (r.norm(dim=-1,keepdim=True)<44.).float(),d.amin(-1,keepdim=True).clamp(-8,12)/8.),-1)
        return f,d

    def code(self,x):
        return self.encoder(self.features(x)[0]).float()

    def step(self,x,u):
        f,d0=self.features(x)
        emb=self.encoder(f)
        p=x[...,:2]
        b=x[...,2:4]
        t=x[...,4:6]
        carry=x[...,6:8]@self.kernel[1]+x[...,8:10]@self.kernel[2]
        raw=p+u@self.kernel[0]+carry
        q=raw.clamp(9.3,213.6)
        end,d1=self.near(local(q-b,t))
        dynamic=torch.cat((end,local(u,t),local(q-p,t)/12.,local(carry,t)/5.,(d1-d0)/15.),-1)
        y=self.update(torch.cat((f,emb,dynamic),-1)).float()
        near=torch.minimum(d0,d1).amin(-1,keepdim=True)
        contact=((9.-near)*.20).clamp(0.,1.)
        # Model the deviations of commanded pusher travel as well as the T.
        px=(q+rot(y[...,:2]*5.,t)).clamp(9.,214.)
        move=rot(y[...,2:4]*5.*contact,t)
        theta=.20*y[...,4]*contact.squeeze(-1)
        obj=rot(t,torch.stack((theta.cos(),theta.sin()),-1))
        z=torch.cat([px,b+move,obj],-1)
        return next_state(x,z,u),emb.float()+y[...,5:]

    def rollout(self,x,a):
        states=[]
        for j in range(a.shape[-2]):
            x,_=self.step(x,a[...,j,:])
            states.append(x)
        return torch.stack(states,-2)

    def objective(self,obs,u,match=True):
        # Each observation becomes a target in the same trainable embedding
        # used for the current state. Predicted transitions consume no future frames.
        h=u.shape[1]
        x=obs[:,0]
        pred=[]
        latent=[]
        for i in range(h):
            x,z=self.step(x,u[:,i])
            pred.append(x)
            latent.append(z)
        seq=torch.stack(pred,1)
        truth=obs[:,1:]
        err=seq[...,:6]-truth[...,:6]
        def charb(d):
            return (d.square().sum(-1)+.06**2).sqrt()
        agent=charb(err[...,:2])
        block=charb(err[...,2:4])
        angle=(400.*err[...,4:6].square().sum(-1)+.06**2).sqrt()
        norm=torch.arange(1,h+1,device=x.device,dtype=torch.float).sqrt()
        motion=((agent*.68+block+angle*.95)/norm).mean()
        target=self.code(truth)
        future=torch.stack(latent,1)
        code=F.smooth_l1_loss(future,target,beta=.1)
        reg=F.relu(.42-target.flatten(0,1).std(0)).mean()
        loss=motion+.1*reg+(.55 if match else 0.)*code
        return loss,torch.stack([loss,agent.mean(),block.mean(),angle.mean(),code,reg]).detach()


def load(path,device):
    ck=torch.load(Path(path),map_location='cpu',weights_only=True)
    assert ck['step']==ck['steps']-1 and ck['data']=='8d3a37dad7a5'
    m=SurfaceJEPA(**ck['config'])
    m.load_state_dict(ck['model'])
    return m.eval().requires_grad_(False).to(device)

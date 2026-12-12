"""Receding-horizon search around prospective contacts, using a learned free response."""
from __future__ import annotations
import math
import numpy as np
import torch
from fiber.anchor import operators,dct
from .model import rot,local


def unit(x):
    return x*x.square().sum(-1,keepdim=True).clamp_min(1.e-6).rsqrt()


def cross(x):
    return torch.stack([-x[...,1],x[...,0]],-1)


def circle(theta):
    return torch.cat([theta.cos(),theta.sin()],-1)


def error(z,g):
    dist=(z[...,2:4]-g[...,2:4]).norm(dim=-1)
    turn=local(z[...,4:6],g[...,4:6])
    angle=torch.atan2(turn[...,1],turn[...,0]).abs()
    return dist,angle


def pick(obj,idx):
    return obj.gather(1,idx[...,None,None].expand(-1,-1,*obj.shape[2:]))


class ArcSearch:
    """Anchor an approach and a stroke. Rank the learned T motion, then refine."""
    def __init__(self,model,h=14,n=192,iters=2,keep=8,scale=30.,jitter=.205):
        self.m=model
        self.device=model.kernel.device
        self.h,self.n,self.keep,self.iters=h,n,keep,iters
        self.scale,self.jitter=scale,jitter
        assert h>=6 and n%(4*keep)==0
        self.times=torch.arange(1,h+1,dtype=torch.float32,device=self.device)
        # Displacements over the full path are linear in past and planned commands.
        op=operators(model.kernel[:3].cpu().numpy().astype(float),h)[0]
        inverse=np.linalg.inv(op[4:])
        self.affine=torch.as_tensor(np.concatenate([inverse,-op[[2,3,0,1]]@inverse]),
                                    dtype=torch.float32,device=self.device)
        self.basis=(dct(h,6)*torch.tensor([1.8,1.55,1.35,1.,.7,.5])[:,None]).to(self.device)

    def commands(self,x,points):
        v=points-x[:,None,None,:2]
        h=x[:,None,6:10].expand(-1,v.shape[1],-1)
        a=torch.cat((v.flatten(-2),h),-1)@self.affine
        return a.unflatten(-1,(self.h,2)).clamp_(-1.,1.)

    def approach(self,x,g,count):
        """Draw contact lines. Some directly drive, others go around either side first."""
        b=x.shape[0]
        p=x[:,None,:2]
        obj=x[:,None,2:4]
        delta=g[:,None,2:4]-obj
        bearing=torch.atan2(delta[...,1:],delta[...,:1])
        r=torch.rand(b,count,14,device=self.device)
        def f(i):
            return r[...,i:i+1]
        # Half the strokes are centred on the desired translation. Keep a
        # range of independent approach directions for large rotations.
        theta=bearing+(f(1)-.5)*torch.where(f(0)<.48,1.14,2*math.pi)
        d=circle(theta)
        v=cross(d)
        off=(f(2)-.5)*torch.where(f(3)<.6,46.,19.)
        near=obj+off*v
        direct=f(4)<.31
        staging=(near-d*(32.+f(5)*19.)).clamp(9.,214.)
        staging=torch.where(direct,p,staging)
        # Two-side detours, mixed with a direct approach.
        lateral=torch.where(f(6)<.5,1.,-1.)
        middle=obj+v*lateral*(40.+f(8)*18.)+d*(f(9)-.5)*34.
        middle=middle.clamp(9.,214.)
        middle=torch.where(direct|(f(7)<.55),p,middle)
        forward=unit(near-staging)
        aim=(near+forward*(delta.norm(dim=-1,keepdim=True)*(.3+.82*f(11))+12.+19.*f(12))).clamp(9.,214.)
        bend=near+cross(forward)*(f(13)-.5)*16.
        bend=torch.where(f(3)<.25,bend,near)
        speed=9.5+7.*f(10)
        speed=torch.where((delta.norm(dim=-1,keepdim=True)<25.)&(f(7)<.45),speed*.55,speed)
        remain=self.times[:,None]*speed[...,None,:]
        pos=p[...,None,:]
        last=p
        for q in (middle,staging,bend,aim):
            step=q-last
            length=step.norm(dim=-1,keepdim=True)[...,None,:].clamp_min(1.e-6)
            pos=pos+(remain/length).clamp(0.,1.)*step[...,None,:]
            remain=remain-length
            last=q
        return self.commands(x,pos)

    def perturb(self,a,count,sigma):
        m=a.shape[1]
        assert count%m==0
        k=count//m
        b=a.shape[0]
        rnd=torch.randn((b,count-m,2,len(self.basis)),device=self.device)
        noise=(rnd@self.basis).transpose(-1,-2)
        # Retain the exact source plan and its variants.
        v=a.repeat(1,k-1,1,1)
        size=torch.rand(b,count-m,1,1,device=self.device)
        out=(v+sigma*(.22+1.62*size.square())*noise).clamp_(-1.,1.)
        return torch.cat([a,out],1)

    def cost(self,x,g,a,scale):
        b,n=a.shape[:2]
        start=x[:,None].expand(-1,n,-1)
        y=self.m.rollout(start.flatten(0,1),a.flatten(0,1)).view(b,n,self.h,-1)
        dist,angle=error(y,g[:,None,None])
        metric=(dist.square()+(angle*scale[:,None,None]).square()).sqrt()
        closer=torch.maximum(dist/8.45,angle/.337)
        # Gentle reward for entering the goal with enough room to brake.
        success=(1.15-closer).clamp(0.,.42)*16.
        # Penalize extrapolating the predicted object silhouette off the tabletop.
        corners=y[...,None,2:4]+rot(self.m.rim,y[...,None,4:6])
        over=((corners-111.5).abs().amax((-1,-2))-109.4).clamp_min_(0.)
        effort=a.square().sum(-1)
        # While far, keep closing in on a useful side of the object.
        desired=y[...,2:4]-unit(g[:,None,None,2:4]-y[...,2:4])*21.
        side=(y[...,:2]-desired).norm(dim=-1)
        guide=(side-26.).clamp_min_(0.)
        motion=y[...,12:14].norm(dim=-1)+20.*y[...,14].abs()
        v=metric-success+3.4*over+.06*guide
        penalty=(.05*effort+.27*over).cumsum(-1)
        total=v+penalty+.16*self.times+.10*motion
        # Choose a likely good stopping point. Break ties with path quality
        # and position for the next planning cycle.
        score=total.amin(-1)+.16*v.mean(-1)+.07*guide[...,-1]
        return score

    def __call__(self,x,g,warm,scale):
        a=torch.cat([self.approach(x,g,3*self.n//4),
                     self.perturb(warm,self.n//4,self.jitter*1.4)],1)
        for i in range(self.iters):
            score=self.cost(x,g,a,scale)
            top=score.topk(self.keep,1,largest=False)
            keep=pick(a,top.indices)
            if i+1<self.iters:
                a=self.perturb(keep,self.n,self.jitter*(.62**i))
        return keep,top.values[:,0]


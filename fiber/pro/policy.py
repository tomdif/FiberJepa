"""Image-only policy entry point. Does not load the benchmark or the simulator."""
from __future__ import annotations
import math
from pathlib import Path
import time
import numpy as np
import torch
from .model import initial,next_state,point_command,load
from .optics import Moments
from .search import ArcSearch,circle,unit,error


class Packed:
    def __init__(self,search,chunk,graph):
        self.search=search
        self.chunk=chunk
        self.cap=None
        if graph and search.device.type=='cuda':
            self.x=torch.zeros(chunk,15,device=search.device)
            self.x[:,:4]=111.5
            self.x[:,4]=1.
            self.g=self.x[:,:6].clone()
            self.warm=torch.zeros(chunk,search.keep,search.h,2,device=search.device)
            self.scale=torch.full((chunk,),search.scale,device=search.device)
            t=torch.cuda.Stream()
            t.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(t):
                for _ in range(2):
                    search(self.x,self.g,self.warm,self.scale)
            torch.cuda.current_stream().wait_stream(t)
            self.cap=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.cap):
                self.v,self.cost=search(self.x,self.g,self.warm,self.scale)

    def solve(self,x,g,warm,scale):
        if self.cap is None:
            return self.search(x,g,warm,scale)
        out=torch.empty_like(warm)
        pred=torch.empty_like(scale)
        for i in range(0,len(x),self.chunk):
            j=min(i+self.chunk,len(x))
            for a,b in zip([x,g,warm,scale],[self.x,self.g,self.warm,self.scale]):
                b[:j-i].copy_(a[i:j])
            self.cap.replay()
            out[i:j]=self.v[:j-i]
            pred[i:j]=self.cost[:j-i]
        return out,pred


class Policy:
    @torch.no_grad()
    def __init__(self,n_envs,device,path='models/pro_0.pt',n=192,h=14,iters=2,chunk=40,
                 graph=1,rng=98257,trace='',scale=30.,jitter=.205,stuck=17,escape=8,trim=42):
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision('high')
        torch.manual_seed(rng)
        self.device=device
        self.n=n_envs
        self.sensor=Moments(device,trim=trim)
        self.model=load(path,device)
        self.search=ArcSearch(self.model,h=h,n=n,iters=iters,scale=scale,jitter=jitter)
        self.solver=Packed(self.search,min(chunk,self.n),bool(graph))
        self.stuck=stuck
        self.escape=escape
        self.trace=trace
        self.t=time.monotonic()

    @torch.no_grad()
    def reset(self,goal_images):
        self.goal=self.sensor(goal_images.to(self.device))
        self.xyz=None
        self.u=torch.zeros(self.n,2,device=self.device)
        self.warm=torch.zeros(self.n,self.search.keep,self.search.h,2,device=self.device)
        self.age=torch.zeros(self.n,device=self.device,dtype=torch.long)
        self.best=torch.full((self.n,),float('inf'),device=self.device)
        self.relief=self.goal.clone()
        self.expires=torch.zeros_like(self.age)
        self.scale=torch.full_like(self.best,self.search.scale)
        self.tick=0
        if self.trace:
            self.record=[]

    def target(self,x,q):
        # If progress stops, try a different translation or rotation priority.
        better=q<self.best-1.75
        self.age=torch.where(better,0,self.age+1)
        self.best=torch.where(better,q,self.best)
        self.expires=(self.expires-1).clamp_min_(0)
        change=self.age>=self.stuck
        self.age=torch.where(change,0,self.age)
        self.best=torch.where(change,q+4.,self.best)
        self.expires=torch.where(change,self.escape,self.expires)
        r=torch.rand((self.n,4),device=x.device)
        theta=r[:,0:1]*(2.*math.pi)
        away=unit(111.5-x[:,2:4])
        side=unit((r[:,1:2]*1.22)*away+circle(theta))
        center=(x[:,2:4]+side*(16.+r[:,2:3]*26.)).clamp_(38.,185.)
        alt=torch.cat([self.goal[:,:2],center,self.goal[:,4:6]],-1)
        self.relief=torch.where(change[:,None],alt,self.relief)
        self.scale=torch.where(change,13.+r[:,3]*38.,self.scale)
        return torch.where((self.expires>0)[:,None],self.relief,self.goal)

    @torch.no_grad()
    def act(self,images):
        z=self.sensor(images.to(self.device))
        x=initial(z) if self.xyz is None else next_state(self.xyz,z,self.u)
        self.xyz=x
        dist,yaw=error(z,self.goal)
        resting=(dist<=8.25)&(yaw<.33)
        q=(dist.square()+(yaw*30.).square()).sqrt()
        target=self.target(x,q)
        ids=torch.nonzero(~resting).flatten()
        u=point_command(x,z[:,:2],self.model.kernel).clamp_(-1.,1.)
        cost=torch.zeros_like(q)
        if ids.numel():
            seq,value=self.solver.solve(x[ids],target[ids],self.warm[ids],self.scale[ids])
            u[ids]=seq[:,0,0]
            cost[ids]=value
            self.warm[ids,:,:-1]=seq[:,:,1:]
        self.u=u
        self.tick+=1
        if self.trace:
            self.record.append(torch.cat([x,u,dist[:,None],yaw[:,None],self.expires[:,None],cost[:,None]],-1))
            if self.tick in (1,10,20,40,60,100,200) or self.tick%50==0 or (self.tick%10==0 and not len(ids)):
                print('commands',self.tick,len(ids),'still outside inner tolerance, seconds',
                      round(time.monotonic()-self.t,2),flush=True)
            if self.tick%10==0 or len(ids)<self.n*.1:
                tmp=Path(self.trace).with_suffix('.writing.npz')
                np.savez(tmp,records=torch.stack(self.record).cpu().numpy(),goal=self.goal.cpu().numpy())
                tmp.replace(self.trace)
        return u


def make_policy(n_envs,device,arg=None):
    options={}
    for pair in (arg or '').split(','):
        if not pair:continue
        name,raw=pair.split('=',1)
        kind=str if name in ('path','trace') else float if name in ('scale','jitter') else int
        options[name]=kind(raw)
    return Policy(n_envs,device,**options)

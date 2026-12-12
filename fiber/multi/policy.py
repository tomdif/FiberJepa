"""RGB block rearrangement with a predictive palm and object model.

A free staging location breaks permutation cycles. A support graph orders
moves of stacked objects. The continuous controller projects the next hand
and wrist motion using the learned contact response at every observation.
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import torch

from .vision import Reader
from .grip import load
from ..evaluate import sha


ORIGIN=np.array([.425,0.,0.])


def metric(x):
    return x*.1+ORIGIN


def wrap(y):
    return (y+np.pi)%(2*np.pi)-np.pi


def rearrange(x,g,arm,attempt):
    """Resolve blocking and support constraints without task information."""
    n=len(x)
    gap=np.linalg.norm(x-g,axis=1)
    solved=gap<.021
    if solved.all():
        solved[gap.argmax()]=False
    dist=np.linalg.norm(x[:,None,:2]-x[None,:,:2],axis=2)
    blocked=((dist<.039)&(x[:,None,2]+.027<x[None,:,2])).any(1)
    ready=[]
    free=[]
    for i in range(n):
        if blocked[i]:
            continue
        new=g[i].copy()
        j=np.arange(n)!=i
        occupied=(np.linalg.norm(x[j,:2]-new[:2],axis=1)<.055)&(x[j,2]>new[2]-.027)
        support=True
        if new[2]>.035:
            under=np.linalg.norm(g[:,:2]-new[None,:2],axis=1)<.018
            under&=abs(g[:,2]-(new[2]-.04))<.012
            support=(under&solved).any()
            if support:
                u=np.flatnonzero(under&solved)[0]
                new[:2]=.8*x[u,:2]+.2*g[i,:2]
        score=np.linalg.norm(arm-x[i])-.8*x[i,2]+.02*attempt[i]
        if not solved[i] and not occupied.any() and support:
            ready.append((score,i,new))
        free.append((score+float(solved[i]),i))
    if ready:
        _,i,to=min(ready,key=lambda y:y[0])
        return i,to,False
    _,i=min(free)
    # Choose a buffer on the free tabletop away from all current and
    # desired positions, with a small travel cost.
    grid=np.mgrid[.322:.529:.025,-.258:.26:.028].reshape(2,-1).T
    taken=np.vstack([x,g])[:,:2]
    clearance=np.linalg.norm(grid[:,None]-taken[None],axis=2).min(1)
    score=clearance.clip(max=.15)-.075*np.linalg.norm(grid-x[i,:2],axis=1)
    dest=grid[score.argmax()]
    return i,np.r_[dest,.02],True


class ObjectFiber:
    def __init__(self,count,seed=0,mode='fiber',rounds=3,visual=None):
        p=f'models/pose_{seed}.pt'
        q=f'models/grip_{seed}.pt'
        self.reader=Reader(p,count)
        self.count=count
        self.net=load(q)
        self.inv=torch.linalg.inv(self.net.kernel)
        self.seed=seed
        self.mode=mode
        self.rounds=rounds
        self.visual=visual
        self.meta=dict(model='ObjectFiber',seed=seed,vision_sha=sha(p),dynamics_sha=sha(q),
                       parameters=sum(v.numel() for m in [self.net,self.reader.net] for v in m.parameters()),
                       mode=mode,rounds=rounds,count=count,arm=visual is None,goal_xyz=visual is None)
        self.reset()

    def reset(self):
        self.i=0
        self.stage='observe'
        self.duration=0
        self.block=0
        self.x=np.zeros((self.count,3))
        self.yaw=np.zeros(self.count)
        self.to=np.zeros(3)
        self.attempts=np.zeros(self.count,int)
        self.carry=False
        self.log=[]
        self.grasp_misses=0
        self.empty=[]
        self.scans=0
        self.buffer=False
        if self.visual is not None:
            self.visual.reset()

    def goto(self,stage):
        self.stage=stage
        self.duration=0

    def choose(self,obs,ee,yaw):
        self.x,self.yaw,self.std,self.layer=self.reader.decode(obs.image,self.empty)
        self.block,self.to,self.buffer=rearrange(self.x,self.goal,ee,self.attempts)
        j=self.block
        u=(self.yaw[j]-yaw+np.pi/4)%(np.pi/2)-np.pi/4
        self.turn=yaw+u
        if abs(self.turn)>2.9:
            self.turn-=np.sign(self.turn)*np.pi/2
        self.source=self.x[j].copy()
        self.attempts[j]+=1
        self.log.append(dict(step=self.i,block=int(j),source=self.source.round(5).tolist(),
                             dest=self.to.round(5).tolist(),yaw=float(self.turn),temporary=self.buffer,
                             uncertainty=float(self.std[j])))
        self.scans+=1

    def targets(self,obs,arm):
        ee=metric(arm[12:15])
        yaw=float(np.arctan2(arm[16],arm[15]))
        opened=arm[17]
        up=.205
        if self.stage=='observe':
            if ee[2]<.222 or opened>.16 or self.duration<2:
                return np.r_[ee[:2],.249],yaw,-.55,.87
            self.carry=False
            self.choose(obs,ee,yaw)
            self.goto('align')
        src=self.source
        dst=self.to
        if self.stage=='align':
            high=np.r_[src[:2],up]
            if (np.linalg.norm(ee-high)>.005 or abs(wrap(self.turn-yaw))>.055) and self.duration<58:
                return high,self.turn,-.4,.91
            self.goto('lower')
        if self.stage=='lower':
            goal=src.copy()
            goal[2]+=.001
            if np.linalg.norm(goal-ee)>.0024 and self.duration<34:
                return goal,self.turn,-.37,.70
            self.goto('close')
        if self.stage=='close':
            if self.duration<9:
                goal=src.copy()
                goal[2]+=.0005
                return goal,self.turn,.48,.28
            self.goto('raise')
            self.carry=True
        if self.stage in ['raise','cross','lower_for_drop'] and opened>2.18:
            self.carry=False
            self.grasp_misses+=1
            self.empty=(self.empty+[(self.block,src.copy())])[-3:]
            self.goto('recover')
        if self.stage=='recover':
            if ee[2]<.215:
                return np.r_[ee[:2],.25],yaw,-.52,.7
            self.goto('observe')
            return np.r_[ee[:2],.25],yaw,-.4,.6
        if self.stage=='raise':
            goal=np.r_[src[:2],up]
            if ee[2]<up-.005 and self.duration<36:
                return goal,self.turn,.48,.69
            self.goto('cross')
        if self.stage=='cross':
            goal=np.r_[dst[:2],up]
            if np.linalg.norm(ee-goal)>.004 and self.duration<70:
                return goal,self.turn,.48,.67
            self.goto('lower_for_drop')
        if self.stage=='lower_for_drop':
            drop=dst.copy()
            drop[2]+=.003
            if np.linalg.norm(ee-drop)>.0026 and self.duration<38:
                return drop,self.turn,.48,.59
            self.goto('release')
        if self.stage=='release':
            drop=dst.copy()
            drop[2]+=.003
            self.carry=False
            if self.duration<9:
                return drop,self.turn,-.45,.18
            self.empty=[]
            self.goto('withdraw')
        if self.stage=='withdraw':
            if ee[2]<.217 and self.duration<36:
                return np.r_[dst[:2],.24],self.turn,-.45,.7
            self.goto('observe')
            return np.r_[ee[:2],.25],yaw,-.5,.65
        raise ValueError(self.stage)

    def approx_object(self,arm):
        j=self.block
        p=metric(arm[12:15])
        if self.carry:
            return p+np.array([0.,0.,.0015])
        if self.stage in ('release','withdraw'):
            return self.to
        if self.stage=='observe':
            return np.array([.425,0.,.02])
        return self.x[j]

    @torch.no_grad()
    def control(self,arm,t,yaw,fingers,speed):
        cur=math.atan2(arm[16],arm[15])
        angle=self.yaw[self.block]*4
        body=np.r_[arm,10*(self.approx_object(arm)-ORIGIN),np.cos(angle),np.sin(angle)].astype(np.float32)
        d=np.r_[10*(t-metric(arm[12:15])),wrap(yaw-cur)]
        cap=np.array([.202,.202,.184,.081])*speed
        want=torch.from_numpy(np.clip(d*.82,-cap,cap).astype(np.float32))
        x=torch.from_numpy(body)
        u=(want@self.inv).clamp(-1,1)
        jaw=x.new_tensor([fingers])
        if self.mode=='fiber':
            for _ in range(self.rounds):
                y,_=self.net.step(x,torch.cat([u,jaw]))
                turn=torch.atan2(y[16]*x[15]-y[15]*x[16],y[15]*x[15]+y[16]*x[16]).view(1)
                actual=torch.cat([y[12:15]-x[12:15],turn])
                u=(u+.84*(want-actual)@self.inv).clamp(-1,1)
        return torch.cat([u,jaw]).numpy()

    def __call__(self,obs):
        if self.visual is None:
            arm=obs.arm
            if not self.i:
                self.goal=metric(obs.targets)
        else:
            arm,self.goal=self.visual.read(obs)
        targets=self.targets(obs,arm)
        control=self.control(arm,*targets)
        self.duration+=1
        self.i+=1
        return control


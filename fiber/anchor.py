"""Causal finite impulse response and fixed-endpoint action parameterization."""
import numpy as np
import torch
from torch import nn


def fit_kernel(z, act, rows, taps=3, robust_rounds=5):
    """IRLS on the observed token increments (time reversed lag order)."""
    rows=np.asarray(rows)
    if (rows<taps-1).any():
        raise ValueError('insufficient causal history')
    x = act[rows[:,None]-np.arange(taps)].reshape(len(rows),-1).astype(np.float64)
    y = (z[rows+1]-z[rows]).astype(np.float64)
    valid=np.isfinite(y).all(1)&np.isfinite(x).all(1)
    x,y=x[valid],y[valid]
    if not len(x):
        raise ValueError('no valid training rows')
    w = np.ones((len(x),1))
    for _ in range(robust_rounds+1):
        xtw=(x*w).T
        beta = np.linalg.solve(xtw@x+np.eye(x.shape[1])*1e-6,xtw@y)
        e = np.linalg.norm(y-x@beta,axis=-1,keepdims=True)
        scale = max(np.median(e)*2,1e-4)
        w = 1/(1+np.square(e/scale))
    return beta.reshape(taps,act.shape[-1],-1).astype(np.float32)


def operators(kernel, horizon):
    """For row-vector inputs, predicted cumulative displacements = [history, plan] @ L."""
    taps,na,nz=kernel.shape
    op=np.zeros((horizon+taps-1,na,horizon,nz),dtype=np.float64)
    for t in range(horizon):
        for j,w in enumerate(kernel):
            op[t+taps-1-j,:,t,:]=w
    cum=op.cumsum(axis=2).reshape((horizon+taps-1)*na,horizon*nz)
    b=cum[(taps-1)*na:,-nz:]
    return cum,b,np.linalg.pinv(b,rcond=1e-5)


class Fiber(nn.Module):
    """Project onto an endpoint fiber of the learned free response.

    The last axis of a is the control, next to last is time. Bounded
    corrections use repeated projection with the residual carried forward.
    """
    def __init__(self,kernel,horizon=25):
        super().__init__()
        self.h=horizon
        self.taps,self.na,self.nz=kernel.shape
        op,b,right=operators(np.asarray(kernel),horizon)
        for name,value in [('kernel',kernel),('op',op),('B',b),('right',right)]:
            self.register_buffer(name,torch.as_tensor(value,dtype=torch.float32))

    def offset(self,history):
        if self.taps==1:
            return history.new_zeros(*history.shape[:-2],self.nz)
        hist=history[...,1-self.taps:,:].flatten(-2)
        return hist @ self.op[:(self.taps-1)*self.na,-self.nz:]

    def path(self,history,a):
        h=history[...,1-self.taps:,:] if self.taps>1 else history[...,0:0,:]
        return (torch.cat((h,a),dim=-2).flatten(-2)@self.op).unflatten(-1,(self.h,self.nz))

    def tangent(self,v):
        x=v.flatten(-2)
        return (x - (x@self.B)@self.right).view_as(v)

    def project(self,a,target,bound=None,iters=4):
        """target is the desired anchor displacement minus causal history."""
        x=a.flatten(-2)
        if bound is None:
            return (x+(target-x@self.B)@self.right).view_as(a)
        for _ in range(iters):
            x=(x+(target-x@self.B)@self.right).clamp(-bound,bound)
        return x.view_as(a)


def dct(h, modes=None):
    k=torch.arange(modes or h,dtype=torch.float32)
    m=torch.cos((torch.arange(h,dtype=torch.float32)[:,None]+.5)*(np.pi/h)*k[None])
    return torch.nn.functional.normalize(m,dim=0).T.contiguous()

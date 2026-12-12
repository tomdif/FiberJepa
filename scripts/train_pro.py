"""Fit Fiber-JEPA to RGB-derived Push-T Pro play trajectories."""
from __future__ import annotations
import argparse,copy,time
from pathlib import Path
import numpy as np
import torch
from fiber.pro.model import initial,next_state,SurfaceJEPA


def transitions(device='cuda',limit=1900):
    d=np.load('data/pro/rgb.npz')
    sig=str(d['digest'])
    assert sig=='8d3a37dad7a5' and limit==1900
    z=torch.as_tensor(d['code'],dtype=torch.float32,device=device)
    u=torch.as_tensor(d['action'],dtype=torch.float32,device=device)
    x=initial(z)
    x[:,1:]=next_state(initial(z[:,:-1]),z[:,1:],u)
    x[:,2:,8:10]=u[:,:-1]
    flat=x.flatten(0,1)
    action=torch.nn.functional.pad(u,(0,0,0,1)).flatten(0,1)
    movement=flat[:,12:14].norm(dim=1)+flat[:,14].abs()*16
    ids=torch.arange(len(flat),device=device)
    close=(flat[:,:2]-flat[:,2:4]).norm(dim=1)<44.
    wall=(flat[:,2:4]-111.5).abs().amax(-1)>77.
    # The largest training horizon is 6. The last 100 full episodes are validation only.
    mask=(ids//201<limit)&(ids%201<=194)
    active=movement.roll(-1)>.65
    hit=movement.roll(-1)>4.
    return (flat,action,ids[mask],ids[mask&close&active],ids[mask&close&(hit|wall)],
            ids[(ids//201>=limit)&(ids%201<=180)],sig)


def train(seed=0,steps=20000,bs=1536,device='cuda',lr=.0018,save=None,graph=True,match=True,width=192):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(seed)
    start=time.perf_counter()
    obs,action,rows,moving,hard,val,sig=transitions(device)
    save=Path(save or f'models/pro_{seed}.pt')
    if not match and save.name==f'pro_{seed}.pt':
        raise ValueError('control weights require a different filename')
    model=SurfaceJEPA(width=width).to(device)
    model.initialize_kernel(np.load('data/pro/kernel.npy'))
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    avg,live=list(ema.parameters()),list(model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.008,fused=device=='cuda')
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,lr,steps,pct_start=.065,cycle_momentum=False)
    print('training',seed,steps,len(rows),len(moving),len(hard),len(val),'params',
          sum(v.numel() for v in live),'match',match,'data',sig,flush=True)
    def get(ids,h):
        ii=ids[:,None]+torch.arange(h+1,device=device)
        return obs[ii],action[ii[:,:-1]]
    def sample(h):
        def pick(r,n):
            return r[torch.randint(len(r),(n,),device=device)]
        return get(torch.cat([pick(rows,bs//3),pick(moving,bs//3),pick(hard,bs-2*(bs//3))]),h)
    v,a=get(val[torch.randperm(len(val),device=device)[:4096]],20)
    def gradient(h):
        opt.zero_grad(set_to_none=True)
        loss,vec=model.objective(*sample(h),match=match)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(live,1.)
        return vec
    log=[]
    means=torch.zeros(6,device=device)
    batch=0
    last=-1
    for i in range(steps):
        n=1 if i<steps*.25 else 2 if i<steps*.50 else 4 if i<steps*.75 else 6
        if n!=last:
            cap=None
            last=n
            begin=i
        if device=='cuda' and graph and i-begin==5:
            torch.cuda.synchronize()
            cap=torch.cuda.CUDAGraph()
            with torch.cuda.graph(cap):
                vec=gradient(n)
        if cap is not None:
            cap.replay()
        else:
            vec=gradient(n)
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg,live,max(.016,1./(1+i)))
            means+=vec
            batch+=1
            if i%500==0 or i==steps-1:
                delta=ema.rollout(v[:,0],a)[...,:6]-v[:,1:,:6]
                def measure(e):
                    return e.norm(dim=-1).mean(0)[[0,3,9,19]].cpu().numpy()
                arm=measure(delta[...,:2])
                obj=measure(delta[...,2:4])
                yaw=measure(delta[...,4:6])*57.296
                rec=dict(step=i,n=n,seconds=time.perf_counter()-start,train=(means/batch).cpu().tolist(),
                         pusher=arm.tolist(),block=obj.tolist(),angle=yaw.tolist())
                print(i,n,round(rec['seconds'],2),'train',np.round(rec['train'],4),
                      'dev px',arm.round(2),obj.round(2),'deg',yaw.round(2),flush=True)
                if not np.isfinite(rec['train']).all() or not np.isfinite(arm+obj+yaw).all():
                    raise ValueError('diverged')
                log.append(rec)
                means.zero_()
                batch=0
                if i%2500==0 or i==steps-1:
                    torch.save(dict(model=ema.state_dict(),config=model.cfg,log=log,steps=steps,step=i,
                                    seed=seed,bs=bs,lr=lr,match=match,graph=graph,data=sig),save.with_suffix('.tmp'))
                    save.with_suffix('.tmp').replace(save)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--bs',type=int,default=1536)
    p.add_argument('--steps',type=int,default=20000)
    p.add_argument('--lr',type=float,default=.0018)
    p.add_argument('--save')
    p.add_argument('--device',default='cuda')
    p.add_argument('--width',type=int,default=192)
    p.add_argument('--no-graph',dest='graph',action='store_false')
    p.add_argument('--no-match',dest='match',action='store_false')
    train(**vars(p.parse_args()))

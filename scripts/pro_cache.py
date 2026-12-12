"""The official play states are used only by the training renderer."""
from pathlib import Path
import time
import torch
import numpy as np
from jepa_dojo.pusht_pro import play
from jepa_dojo.pusht_pro.render_fast import FastRenderer
from fiber.pro.optics import Moments
from fiber.anchor import fit_kernel


@torch.no_grad()
def cache():
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(2)
    t=time.perf_counter()
    root=Path('data/pro')
    d=torch.load(root/'play.pt',map_location='cpu',weights_only=True)
    sig=play.digest(d['arrays'])
    assert sig==play.REFERENCE_DIGEST
    device='cuda'
    render=FastRenderer(224,device=device)
    obs=Moments(device)
    raw=d['arrays']
    total=raw['action'].shape[0]
    codes=[]
    pusher=raw['pusher_pos'].flatten(0,1).to(device)
    block=raw['block_pose'].flatten(0,1).to(device)
    for i in range(0,len(block),512):
        rgb=render.render(pusher[i:i+512],block[i:i+512])
        torch.cuda.synchronize()
        tokens=obs(rgb)
        codes.append(tokens.cpu())
        if i%51200==0:
            print(i,round(time.perf_counter()-t,1),flush=True)
        del rgb
    z=torch.cat(codes).reshape(total,-1,6).numpy()
    a=raw['action'].numpy()
    assert z.shape==(2000,201,6) and a.shape==(2000,200,2)
    assert np.all(np.isfinite(z)) and np.isfinite(a).all()
    print('bounds',z.min((0,1)),z.max((0,1)),flush=True)
    np.savez(root/'rgb.npz',code=z,action=a,digest=sig)
    # Stats use the training partition only.
    flat=z[:1900].reshape(-1,6)
    u=np.pad(a[:1900],((0,0),(0,1),(0,0))).reshape(-1,2)
    ids=np.arange(len(flat))
    mask=(ids%201>=2)&(ids%201<200)
    valid=mask&(abs(flat[:,:2]-111.5).max(1)<80.)&(np.linalg.norm(flat[:,:2]-flat[:,2:4],axis=1)>50)
    kernel=fit_kernel(flat[:,:2],u,np.flatnonzero(valid))
    np.save(root/'kernel.npy',kernel)
    print('free response',kernel.round(4).tolist(),flush=True)
    delta=sum(np.roll(u,j,axis=0)@w for j,w in enumerate(kernel))
    y=np.clip(flat[:,:2]+delta,8.3,214.5)
    err=np.linalg.norm(y-np.roll(flat[:,:2],-1,axis=0),axis=-1)
    for rows in (mask,valid,mask&~valid):
        print(int(rows.sum()),np.percentile(err[rows],[25,50,75,90,95,99,99.9,100]).round(3))
    print(sig,'seconds',time.perf_counter()-t,flush=True)


if __name__=='__main__':
    cache()

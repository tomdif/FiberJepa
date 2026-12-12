"""Revise position hypotheses after empty grasps in a monocular scene."""
import numpy as np
from .clearance import ClearanceFiber
from .memory import ObjectMemory
from .large import project,unproject


class RevisedMemory(ObjectMemory):
    """Keep sensor validity separate from the wrist's reach limits."""
    def filter(self,x,yaw,std,level):
        visible=(x[:,0]>.217)&(x[:,0]<.633)&(abs(x[:,1])<.388)
        lost=(level[:,4]>.65)|(std>1.25)|~visible
        use=lost&(self.trust>0)
        x=x.copy()
        yaw=yaw.copy()
        x[use]=self.xyz[use]
        yaw[use]=self.theta[use]
        self.age+=1
        fresh=~lost
        self.xyz[fresh]=x[fresh]
        self.theta[fresh]=yaw[fresh]
        self.trust[fresh]=1.
        self.age[fresh]=0
        return x,yaw,use,lost


def alternatives(x,index,failed,missing):
    """After independent failed approaches, compare depths along the image ray."""
    prior=np.array([v for j,v,_ in failed if j==index])
    if len(prior)<2:
        return None
    uv=project(x[index])
    cand=unproject(np.repeat(uv[None],3,axis=0),np.array([.02,.06,.10]))
    retries=np.linalg.norm(cand[:,None]-prior[None],axis=-1)<.036
    current=int(np.argmin(np.linalg.norm(cand-x[index],axis=-1)))
    n=retries.sum(1)
    if n[current]<2:
        return None
    other=(np.arange(len(x))!=index)&~missing
    sep=np.linalg.norm(cand[:,None,:2]-x[None,other,:2],axis=2)
    dz=cand[:,None,2]-x[None,other,2]
    support=((sep<.043)&(np.abs(dz-.04)<.013)).any(1)
    inside=(cand[:,0]>=.25)&(cand[:,0]<=.60)&(np.abs(cand[:,1])<.35)
    free=~((sep<.033)&(np.abs(dz)<.021)).any(1)
    valid=inside&free&(support|(cand[:,2]<.08)|missing.any())
    cost=n+.53*np.arange(3)-.81*support+.10*np.abs(np.arange(3)-current)
    cost[~valid]=1e3
    k=cost.argmin()
    if k==current or not valid[k] or n[k]>=n[current]:
        return None
    return cand[k]


class EvidenceFiber(ClearanceFiber):
    def __init__(self,count,seed=0,mode='fiber',rounds=3):
        super().__init__(count,seed,mode,rounds,'clearance')
        self.memory=RevisedMemory(count)
        self.meta.update(strategy='evidence',model='EvidenceFiber')

    def goto(self,stage):
        super().goto(stage)
        if stage=='recover':
            count=sum(j==self.block and np.linalg.norm(q-self.source)<.025 for j,q,_ in self.failed)
            # A repeated empty grasp below a now invisible block removes
            # its authority as a reliable observation on the next scan.
            if count>=2 and self.log[-1]['from_memory']:
                self.memory.trust[self.block]=0.

    def select(self,ee,yaw,cost,use,lost):
        self.revisions=[]
        for j in range(self.count):
            if lost[j] and not use[j]:
                continue
            change=alternatives(self.x,j,self.failed,lost)
            if change is not None:
                self.revisions.append(j)
                self.x[j]=change
        return super().select(ee,yaw,cost,use,lost)

    def choose(self,obs,ee,yaw):
        super().choose(obs,ee,yaw)
        self.log[-1].update(revised=self.revisions)
        # The optical center of a cube may be slightly beyond the action
        # workspace. Target the nearest reachable wrist position.
        self.source=np.clip(self.source,[.25,-.35,.02],[.60,.35,.35])
        self.log[-1]['source']=self.source.round(5).tolist()

"""Read pusher center and a directed T pose from the RGB silhouettes."""
import torch


class Moments:
    def __init__(self,device,trim=0.):
        self.trim=trim
        self.coord=torch.arange(224,dtype=torch.float32,device=device)-111.5
        self.shift=torch.tensor([0.,2*torch.pi/3,-2*torch.pi/3],device=device)

    def __call__(self,im):
        # Pusher and T have different chroma. Ignore white and the gray frame.
        r=im[...,0].float()
        b=im[...,2].float()
        chroma=b-r
        p=(chroma>78).float()
        t=((chroma>17)&(chroma<66)&(r<190)&(b<228)).float()
        def center(mask):
            mass=mask.sum((1,2)).clamp_min(1.)
            x=(mask.sum(1)*self.coord).sum(-1)/mass
            y=(mask.sum(2)*self.coord).sum(-1)/mass
            return x,y
        px,py=center(p)
        cx,cy=center(t)
        if self.trim>0:
            # The first moment is robust to isolated color errors, unlike
            # the third. Keep only the locally connected object's extent.
            # Radius of the longest visible corner is about 35 pixels.
            dx=(self.coord-cx[:,None]).square()
            dy=(self.coord-cy[:,None]).square()
            t=t*((dx[:,None,:]+dy[:,:,None])<=self.trim**2)
            cx,cy=center(t)
        x=self.coord-cx[:,None]
        y=self.coord-cy[:,None]
        x2=x.square()
        y2=y.square()
        def moment(a,b):
            return (a*b).sum(1)
        sx=t.sum(1)
        sy=t.sum(2)
        m20=moment(x2,sx)
        m02=moment(y2,sy)
        tx=(t*x[:,None]).sum(2)
        ty=(t*y[:,:,None]).sum(1)
        m11=moment(tx,y)
        # Third harmonic gives three possible orientations. The second
        # harmonic identifies which one points toward the long arm.
        real=moment(x*x2,sx)-3*moment(tx,y2)
        imag=3*moment(ty,x2)-moment(y*y2,sy)
        angle=torch.atan2(real,-imag)[:,None]/3+self.shift
        score=(m02-m20)[:,None]*torch.cos(2*angle)-2*m11[:,None]*torch.sin(2*angle)
        theta=angle.gather(1,score.argmax(1,keepdim=True)).squeeze(1)
        return torch.stack([px+111.5,py+111.5,cx+111.5,cy+111.5,theta.cos(),theta.sin()],1)

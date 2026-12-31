"""Calibrated camera geometry. Inputs are pixels, intrinsics and camera extrinsics only."""
import numpy as np
import cv2

def ring(rgb,depth,pose,fovy):
    # Pick out the magenta fiducial. World x,y are obtained by backprojection
    # then a circle fit, so a partly occluded rim need not be centered in-frame.
    h,w=depth.shape
    r,g,b=cv2.split(rgb)
    v,u=np.nonzero((r>52)&(b>42)&(g<.55*r)&(b>.56*r)&(depth>0)&(depth<1.45))
    if u.size<12:return None
    f=.5*h/np.tan(np.deg2rad(fovy/2))
    rays=np.column_stack(((u+.5-w/2)/f,(h/2-.5-v)/f,-np.ones(len(v))))
    xyz=pose[0]+(rays*depth[v,u,None])@pose[1].T
    xyz=xyz[np.abs(xyz[:,2]-np.median(xyz[:,2]))<.006]
    if len(xyz)<10:return None
    for _ in range(2):
        p=xyz[:,:2]
        off=p.mean(axis=0)
        xy=p-off
        center=np.linalg.lstsq(np.column_stack((2*xy,np.ones(len(p)))),(xy**2).sum(axis=1),rcond=None)[0][:2]+off
        rad=np.linalg.norm(p-center,axis=1)
        radius=np.median(rad)
        xyz=xyz[np.abs(rad-radius)<.0032]
        if len(xyz)<10:return None
    if not .026<radius<.041:return None
    return np.r_[center,np.median(xyz[:,2])-.001]

class Tracker:
    def __init__(self):
        self.t=-1
        self.center=None
        self.v=np.zeros(3)

    def update(self,t,point):
        if point is not None:
            if self.center is not None and self.t<t and t-self.t<.16:
                self.v=.45*self.v+.55*np.clip((point-self.center)/(t-self.t),-.2,.2)
            else:self.v[:]=0
            self.center=point
            self.t=t
        if self.center is None or t-self.t>.15:return None
        return self.center+self.v*min(.07,t-self.t)

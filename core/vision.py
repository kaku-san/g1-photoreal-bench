"""MuJoCo offscreen observation bus. Only images and robot sensors leave the renderer."""
from pathlib import Path
from zipfile import ZipFile
import json,hashlib,time
import numpy as np
import mujoco as mj
import cv2
from policies.vision_pose import ring,Tracker
cv2.setNumThreads(1)

class Observer:
    def __init__(self,m,out,world='cafe',live=False):
        self.world=world
        self.m=m
        self.out=Path(out)
        self.out.mkdir(parents=True,exist_ok=True)
        self.live=live
        self.action={}
        self.frames=ZipFile(self.out/'observations.zip','x',allowZip64=True)
        self.index=(self.out/'observations.jsonl').open('x')
        self.tracker=Tracker()
        m.vis.quality.offsamples=0
        self.renderer=mj.Renderer(m,360,640)
        self.opt=mj.MjvOption()
        self.opt.geomgroup[3:]=0
        self.opt.sitegroup[:]=0
        self.fovy=float(m.cam('head_cam').fovy[0])
        self.agent=None
        if live:
            import os
            if os.getenv("WORLD_BENCH_CONTACT")=="1":
                from policies.contact_review import Review as Supervisor
            else:
                from policies.astra_vision import Supervisor
            self.agent=Supervisor(self.out,world)
        self.start=None

    def snap(self,d,cam,width,height,with_depth):
        r=self.renderer
        r.update_scene(d,camera=cam,scene_option=self.opt)
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
        r.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
        rect=mj.MjrRect(0,0,width,height)
        rgb=np.empty((height,width,3),np.uint8)
        z=np.empty((height,width),np.float32) if with_depth else None
        mj.mjr_render(rect,r.scene,r._mjr_context)
        mj.mjr_readPixels(rgb,z,rect,r._mjr_context)
        if with_depth:
            near=self.m.vis.map.znear*self.m.stat.extent
            far=self.m.vis.map.zfar*self.m.stat.extent
            z=near*far/(near+z[::-1]*(far-near))
        return rgb[::-1],z

    def estimate(self,d,step):
        t=step/600
        if self.start is None:self.start=time.monotonic()
        if self.live:time.sleep(max(0,self.start+t-time.monotonic()))
        point=None
        if step%30==0:
            rgb,z=self.snap(d,'head_cam',640,360,True)
            # The camera is rigidly attached to the torso. It carries no object state.
            pose=(d.cam('head_cam').xpos.copy(),d.cam('head_cam').xmat.reshape(3,3).copy())
            depth=np.clip(z*10000,0,65535).round().astype('uint16')
            pixels={'head':rgb,'depth':depth}
            for cam in ['right_wrist','left_wrist']:
                pixels[cam]=self.snap(d,cam,320,240,False)[0]
            if self.world=='cafe':
                point=ring(rgb,depth*.0001,pose,self.fovy)
            images={}
            for k,img in pixels.items():
                ok,b=cv2.imencode('.png',img if k=='depth' else img[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
                if not ok: raise IOError('PNG encoding failed')
                images[k]=b.tobytes()
                self.frames.writestr(f'{step:05}/{k}.png',images[k])
            info={'step':step,'wall':time.monotonic()-self.start,
                  'sha256':{k:hashlib.sha256(v).hexdigest() for k,v in images.items()},
                  'camera':[a.tolist() for a in pose],'fovy':self.fovy,
                  'rim':point.tolist() if point is not None else None,'sensors':d.sensordata.tolist()}
            self.index.write(json.dumps(info)+'\n');self.index.flush()
            if self.live:self.action=self.agent.tick(info,images)
        return self.tracker.update(t,point)

    def close(self):
        self.frames.close();self.index.close()
        self.renderer.close()
        if self.agent:self.agent.close()

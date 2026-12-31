"""Separate two-review pilot. Keep both simulator time and wall latency bounded."""
import json
import os
from pathlib import Path
import time
import numpy as np
from policies.astra_vision import Supervisor,BOUNDS
from core.record import sha,dump
import cv2

# Request again at first contact or load-bearing phase. These are fixed times,
# never triggered by privileged object information. Deadlines in simulator s.
WINDOWS={'cafe':(1.75,3.82),'warehouse':(2.35,5.60),'server_rack':(.75,2.63)}

class Review(Supervisor):
    def __init__(self,folder,world):
        super().__init__(folder,world)
        self.review=False
    def tick(self,info,images):
        start,deadline=WINDOWS[self.world]
        t=info['step']/600
        if not self.review and t < start:
            return super().tick(info,images)
        if not self.review:
            if not self.done:self.event('timeout')
            self.token=os.urandom(12).hex()
            self.review=True
            self.done=False
            self.allowed={'seat':BOUNDS['cafe']['seat']} if self.world=='cafe' else BOUNDS[self.world]
            def camera(k):
                return cv2.imdecode(np.frombuffer(images[k],np.uint8),1)
            tile=np.vstack((camera('head'),np.hstack((camera('left_wrist'),camera('right_wrist')))))
            prompt=self.out/'contact.png'
            cv2.imwrite(str(prompt),tile,[cv2.IMWRITE_PNG_COMPRESSION,1])
            name=self.token+'.png'
            (self.mail/name).write_bytes(prompt.read_bytes())
            req=dict(id=self.token,world=self.world,image=name,sha256=sha(prompt),
                     sensor_L_R_force_torque_touch=info['sensors'][-18:],allowed=self.allowed,
                     step=info['step'],wall=info['wall'],current=self.action.copy(),deadline_s=deadline,
                     review='contact')
            self.event('request',**{k:v for k,v in req.items() if k!='id'})
            self.begin=time.monotonic()
            dump(self.mail/'request.json',req)
        path=self.mail/(self.token+'.json')
        if not self.done and path.is_file():
            self.done=True
            try:
                cmd=json.loads(path.read_text())
                if not isinstance(cmd,dict) or set(cmd)!=set(self.allowed):raise ValueError()
                values={k:float(v) for k,v in cmd.items()}
                if not all(lo<=values[k]<=hi for k,(lo,hi) in self.allowed.items()):raise ValueError()
                latency=time.monotonic()-self.begin
                valid=max(t,start+latency)<deadline
                if valid:self.action.update(values)
                self.event('accepted' if valid else 'late',action=values,step=info['step'],wall=info['wall'],latency_s=latency)
            except (ValueError,TypeError,KeyError):
                self.event('invalid',step=info['step'])
        return self.action

"""One asynchronous decision per episode. Never stop dynamics waiting for a reply."""
import os,json,time,hashlib
from pathlib import Path
from core.record import dump
import numpy as np,cv2

BOUNDS={'cafe':dict(pace=(.84,1.19),seat=(.001,.016)),
        'warehouse':dict(grip_delta=(-6.,6.)),'server_rack':dict(push_delta=(-2.,2.))}
DEADLINE=dict(cafe=3.2,warehouse=4.6,server_rack=2.63)
class Supervisor:
    def __init__(self,folder,world):
        self.out=folder
        self.world=world
        self.log=(folder/'decisions.jsonl').open('x')
        self.mail=Path(os.environ.get('WORLD_BENCH_MAIL',folder/'bridge'))
        self.mail.mkdir(parents=True,exist_ok=True)
        self.sent=False
        self.done=False
        self.action={}
        self.token=os.urandom(12).hex()
    def event(self,kind,**fields):
        row={'event':kind,'id':self.token,**fields}
        self.log.write(json.dumps(row)+'\n'); self.log.flush()
    def tick(self,info,images):
        if not self.sent:
            # Composite of exactly the three concurrent camera streams. No score, mass,
            # seed, geometry, depth-derived object pose or configuration is sent.
            image=lambda k:cv2.imdecode(np.frombuffer(images[k],np.uint8),1)
            tile=np.vstack((image('head'),np.hstack((image('left_wrist'),image('right_wrist')))))
            payload=cv2.imencode('.png',tile,[cv2.IMWRITE_PNG_COMPRESSION,1])[1].tobytes()
            name=self.token+'.png'
            (self.mail/name).write_bytes(payload)
            (self.out/'prompt.png').write_bytes(payload)
            ft=info['sensors'][-18:]
            self.sent=True
            self.begin=time.monotonic()
            self.time0=self.begin-info['wall']
            req=dict(id=self.token,world=self.world,image=name,sha256=hashlib.sha256(payload).hexdigest(),
                     sensor_L_R_force_torque_touch=ft,allowed=BOUNDS[self.world],step=info['step'],wall=info['wall'])
            self.event('request',**{k:v for k,v in req.items() if k!='id'})
            dump(self.mail/'request.json',req)
        reply=self.mail/(self.token+'.json')
        if not self.done and reply.is_file():
            self.done=True
            now=time.monotonic()
            try:
                cmd=json.loads(reply.read_text())
                if not cmd or not set(cmd)<=set(BOUNDS[self.world]): raise ValueError()
                parsed={k:float(np.clip(float(v),*BOUNDS[self.world][k])) for k,v in cmd.items()}
                if not all(np.isfinite(v) for v in parsed.values()): raise ValueError()
                valid=max(info['step']/600,now-self.time0)<DEADLINE[self.world]
                if valid:self.action=parsed
                self.event('accepted' if valid else 'late',action=parsed,step=info['step'],wall=now-self.time0,latency_s=now-self.begin)
            except (ValueError,TypeError,KeyError):
                self.event('invalid',step=info['step'])
        return self.action
    def close(self):
        if not self.done:self.event('timeout')
        self.log.close()

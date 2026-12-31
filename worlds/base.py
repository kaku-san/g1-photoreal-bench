"""World registry. The physics module owns simulation and the audit is a separate reader."""
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

@dataclass(frozen=True)
class World:
    name: str
    modes: tuple
    @property
    def physics(self):return import_module('worlds.'+self.name+'.physics')
    def sample_seed(self,seed):return self.physics.sample_seed(seed)
    def build_mjcf(self,seed):
        arg=self.sample_seed(seed) if self.name=='warehouse' else seed
        return self.physics.build_mjcf(arg)
    def run(self,folder,seed,mode):
        if mode not in self.modes:raise ValueError(f'Unknown {self.name} controller {mode}')
        if (Path(folder)/'trajectories.npz').exists():raise FileExistsError(folder)
        return self.physics.run(folder,seed,mode)
    def audit_trial(self,a,meta):return import_module('worlds.'+self.name+'.audit').audit_trial(a,meta)
    def build_blender_stage(self):return Path(__file__).parent/self.name/'stage_blender.py'

COMMON=('oracle','heuristic','astra_vision')
WORLDS={w:World(w,COMMON+(extra,)) for w,extra in [('cafe','vision'),('server_rack','bimanual'),('warehouse','tactile')]}

if __name__=='__main__':
    import argparse,json
    from core.record import encode
    p=argparse.ArgumentParser()
    p.add_argument('world',choices=WORLDS)
    p.add_argument('mode')
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--count',type=int,default=1)
    p.add_argument('--output',type=Path,default=Path('runs/new'))
    args=p.parse_args()
    for i in range(args.first,args.first+args.count):
        out=args.output/args.world/args.mode/f'{i:03}'
        print(json.dumps(WORLDS[args.world].run(out,i,args.mode),default=encode),flush=True)

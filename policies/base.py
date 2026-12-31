"""Policy boundaries. Adapters are deliberately world-specific."""
from typing import Protocol,Mapping
import numpy as np

class Policy(Protocol):
    def reset(self,obs_spec:Mapping): ...
    def act(self,obs:Mapping,t_sim:float,t_wall:float)->np.ndarray: ...

class ArmPolicy:
    """Expose an observation-only café policy behind reset/act."""
    def __init__(self,reactive=False):
        self.reactive=reactive
        self.reset({})
    def reset(self,obs_spec):
        from policies.heuristic_v2 import CafePolicy
        self.inner=CafePolicy(reactive=self.reactive)
    def act(self,obs,t_sim,t_wall=None):
        return self.inner.act({k:obs[k] for k in ('qpos','rim','right_force') if k in obs},t_sim,t_wall)

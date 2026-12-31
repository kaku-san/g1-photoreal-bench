"""Experimental release controller. Uses the same observation as CafePolicy."""
from policies.heuristic_v2 import CafePolicy


class CompliantRelease(CafePolicy):
    def __init__(self):
        super().__init__(reactive=True)

    def act(self, obs, t_sim, t_wall=None):
        # Reduce commanded seating depth while the wrist is compressed.
        # Latch the relief through release to avoid pushing again as fingers open.
        if 3.94 <= t_sim <= 4.27:
            compression = max(0., -float(obs["right_force"][2]) - 3.)
            self.seat = max(-0.006, self.seat - min(0.0015, compression * 0.00012))
        return super().act(obs, t_sim, t_wall)

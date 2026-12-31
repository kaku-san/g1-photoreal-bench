"""Paired physical probes from the same 30 mm G1 lift. Local CPU only."""

import copy
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from policies.wbc_balance import ease
from worlds.mystery.control import Policy
from worlds.mystery.scene import make, sample
from worlds.warehouse.stage import SOURCE

TRAIN = range(40000, 40012)
TEST = range(41000, 41024)
ARCS = (0, 2, 6, 14)
START, STOP = 1440, 1680
ROOT = Path("runs/fragile_probe")
OUT = Path("results/fragile_probe")


class Ask(Policy):
    arc = 0

    def arms_ik(self, yaw, x, y, z, iterations):
        t = self.current / 600
        pulse = ease((t - 2.40) / 0.175) - ease((t - 2.575) / 0.175)
        angle = self.arc * 0.001 / SOURCE * pulse
        self.k.qpos[19] += angle
        super().arms_ik(yaw + angle, x, y, z, iterations)


def advance(m, d, c, lo, hi):
    box = m.geom("cardboard").id
    deck = m.geom("deck").id
    pads = [m.geom(n + "_pad").id for n in ("left", "right")]
    rail = int(m.joint("rail").qposadr[0])
    body = m.body("box").id
    tmp = np.zeros(6)
    rows = []
    for k in range(lo, hi):
        d.ctrl[:] = c.command(
            d.qpos[:50],
            d.qvel[:49],
            (d.sensor("left_force").data, d.sensor("right_force").data),
            k,
        )
        mj.mj_step(m, d)
        force = {deck: 0.0, pads[0]: 0.0, pads[1]: 0.0}
        for i in np.flatnonzero((d.contact.geom == box).any(axis=1)):
            other = int(d.contact.geom[i].sum()) - box
            if other in force:
                mj.mj_contactForce(m, d, i, tmp)
                force[other] += tmp[0]
        rows.append(
            [*c.load, *c.press, d.qpos[rail] * 1000, *d.xpos[body], *force.values()]
        )
    return np.array(rows)


def twin(args):
    seed, loose = args
    spec = sample(seed * 10 + 3)
    m = make(spec)
    if not loose:
        m.dof_damping[m.joint("rail").dofadr[0]] = 10000.0
    c = Ask("dwell")
    d = mj.MjData(m)
    d.qpos[:50] = c.initial.qpos[:50]
    d.ctrl[:] = c.initial.ctrl
    mj.mj_forward(m, d)
    state = hashlib.sha256(
        d.qpos.tobytes()
        + d.qvel.tobytes()
        + d.subtree_com.tobytes()
        + m.body_mass.tobytes()
        + m.body_inertia.tobytes()
    ).hexdigest()
    base = advance(m, d, c, 0, START)
    out = {}
    for arc in ARCS:
        cc = copy.deepcopy(c)
        dd = copy.copy(d)
        cc.arc = arc
        out[str(arc)] = advance(m, dd, cc, START, STOP)
    path = ROOT / f"{seed}-{loose}.npz"
    np.savez_compressed(path, prefix=base, state=state, mass=spec["mass"], **out)
    return (
        seed,
        loose,
        [
            (k, round(abs(v[:, 4]).max(), 1), round(1000 * (v[-1, 7] - base[0, 7])))
            for k, v in out.items()
        ],
    )


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(twin, [(s, l) for s in [*TRAIN, *TEST] for l in (0, 1)]):
            print(result, flush=True)

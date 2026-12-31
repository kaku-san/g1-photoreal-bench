"""Contact-only server-rack insertion. Run using python -m worlds.server_rack.physics."""

import xml.etree.ElementTree as ET
from functools import lru_cache

import mujoco as mj
import numpy as np

from core.robot import tree

from .control import Controller
from .geometry import add_rack, sample_seed

HZ = 600
PULL_N = 2.0
PULL_START = 3.3
SECONDS = 4.0


def build_mjcf(seed=0, *, no_springs=False):
    root = tree()
    root.find("option").attrib.update(
        solver="Newton", iterations="20", cone="elliptic", impratio="4"
    )
    add_rack(root, sample_seed(seed))
    if no_springs:
        # Negative control. Keep all collision geometry, remove only preload.
        for side in (-1, 1):
            root.find(f".//joint[@name='latch_{side}_slide']").set("stiffness", "0")
    return ET.tostring(root, encoding="unicode")


@lru_cache(maxsize=1)
def _model(seed, no_springs):
    """Reuse an immutable model across paired policies. Each gets fresh MjData."""
    return mj.MjModel.from_xml_string(build_mjcf(seed, no_springs=no_springs))


def run(out, seed=0, mode="oracle", *, no_springs=False, **kwargs):
    from core.record import Recorder

    from .audit import WATCH

    m = _model(seed, no_springs)
    d = mj.MjData(m)
    if mode == "bimanual":
        from .guide import CableGuide

        controller = CableGuide(m)
    else:
        controller = Controller(m, mode)
    controller.reset(d)
    meta = sample_seed(seed) | {"latch_stiffness_n_m": 0 if no_springs else 2200}
    rec = Recorder(m, out, "server_rack", seed, mode, meta=meta, watch=WATCH)
    vision = None
    if mode == "astra_vision":
        from core.vision import Observer

        vision = Observer(m, out, world="server_rack", live=True)
    try:
        for i in range(int(SECONDS * HZ)):
            if vision and i % 30 == 0:
                vision.estimate(d, i)
                controller.push_delta = np.clip(
                    vision.action.get("push_delta", 0.0), -2.0, 2.0
                )
            if i % 5 == 0:
                controller.act(d, i / HZ)
            if round(PULL_START * HZ) <= i < round((PULL_START + 0.5) * HZ):
                d.body("plug").xfrc_applied[0] = -PULL_N
            else:
                d.body("plug").xfrc_applied[0] = 0
            mj.mj_step(m, d)
            rec.capture(d, controller.phase)
    finally:
        if vision:
            vision.close()
    return rec.finish()


if __name__ == "__main__":
    import argparse
    import json

    from core.record import encode

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument(
        "--no-springs",
        action="store_true",
        help="Run a negative control with unpowered detents",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=("heuristic", "oracle", "astra_vision", "bimanual"),
        default="heuristic",
    )
    print(json.dumps(run(**vars(parser.parse_args())), default=encode, indent=2))

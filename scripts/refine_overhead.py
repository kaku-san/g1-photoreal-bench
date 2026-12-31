"""Use the original ACT initialization and a coherent, clutter-clearing demonstration set."""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.hf_private import digest


def render(e):
    import mujoco as mj

    from scripts.cafe_runtime import model, rgb

    with np.load(f"high/{e:03}.npz") as d:
        assert int(d["seed"]) == e and bool(d["verified"]) and 0 <= e < 80
        poses = d["pose"]
    m = model(e)
    m.vis.quality.offsamples = 0
    data = mj.MjData(m)
    views = []
    with mj.Renderer(m, height=128, width=128) as r:
        for p in poses:
            data.qpos[:] = p
            mj.mj_forward(m, data)
            views.append(rgb(r, data))
    np.save(f"high/{e:03}.npy", views)
    return e


def load_high():
    meta = json.loads(Path("high/manifest.json").read_text())
    assert [m["seed"] for m in meta] == list(range(80))
    seeds = [m["seed"] for m in meta if m["verified"]]
    assert len(seeds) > 35
    for e in seeds:
        assert digest(f"high/{e:03}.npz") == meta[e]["sha256"]
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
        for i, e in enumerate(pool.map(render, seeds)):
            if i % 10 == 0:
                print("overhead demonstrations", i + 1, flush=True)
    im = np.zeros((80, 112, 2, 128, 128, 3), np.uint8)
    x = np.zeros((80, 112, 43))
    a = np.zeros((80, 112, 93))
    xy = np.zeros((80, 112, 2))
    for e in seeds:
        im[e] = np.load(f"high/{e:03}.npy")
        with np.load(f"high/{e:03}.npz") as f:
            x[e], a[e] = f["state"], f["action"]
            xy[e] = f["pose"][:, -203:-201]
            xy[e, 29:] = xy[e, 28]
    return im, x, a, xy, seeds

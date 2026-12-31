"""Randomized, continuous, five-G1 grocery service."""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from policies.wbc_balance import Balance, ease
from worlds.warehouse.physics import build_mjcf, sample_seed
from worlds.warehouse.stage import part, vec

from .counter import allocate, checkout
from .fetch_walk import fetch

HZ = 400
RATE = 50
N = 5
SEP = 1.55
X = 0.395
Z = 0.806
W = 0.124
D = 0.073
H = 0.075
T = 16
OFFSET = 0.565
PACK = 2.25


def plan(seed):
    rng = np.random.default_rng(seed)
    orders = json.loads(
        subprocess.check_output(
            [
                "node",
                "-e",
                f"""const k=require('./worlds/kirana/engine.js');
    console.log(JSON.stringify(k.orders({int(seed)},true).slice(0,5).map(o=>({{items:o.ids.map(id=>({{id,name:k.items[id].name,size:k.items[id].size}})),label:k.labels[o.k]}}))))""",
            ]
        )
    )
    names = rng.permutation(["Asha", "Ravi", "Kabir", "Meera", "Dev"])
    tickets = []
    for i, j in enumerate(rng.permutation(5)):
        o = orders[j]
        for pack in o["items"]:
            pack["kg"] = round(float(rng.uniform(0.052, 0.106)), 3)
        tickets.append(
            dict(
                **o,
                guest=str(names[j]),
                order=int(seed * 10 + j + 1),
                arrival=round(float(0.15 + j * 0.35 + rng.uniform(0, 0.2)), 2),
                lane=i + 1,
                dest=round(float(rng.uniform(2.4, 2.95)), 2),
                speed=round(float(rng.uniform(0.64, 0.77)), 2),
            )
        )
    # Stock each outlet with the order and other available products.
    catalog = json.loads(
        subprocess.check_output(
            [
                "node",
                "-e",
                "console.log(JSON.stringify(require('./worlds/kirana/engine.js').items))",
            ]
        )
    )
    for o in tickets:
        stock = [item.copy() for item in o["items"]]
        unused = [u for u in range(len(catalog)) if u not in {s["id"] for s in stock}]
        for sku in rng.choice(unused, 5 - len(stock), replace=False):
            stock.append(
                {
                    "id": int(sku),
                    "kg": 0.078,
                    "name": catalog[sku]["name"],
                    "size": catalog[sku]["size"],
                }
            )
        rng.shuffle(stock)
        o["slots"] = stock
    stations = [
        {k: o.pop(k) for k in ("slots", "speed", "lane", "dest")} for o in tickets
    ]
    return allocate(tickets, stations)


def px(i):
    return f"s{i}_" if i else ""


def model(tickets, bagging=False, *, shelf=None):
    root = ET.fromstring(build_mjcf(sample_seed(0)))
    walk = ET.parse("upstream/g1.xml")
    opts = root.find("option")
    opts.set("timestep", str(1 / HZ))
    opts.set("jacobian", "sparse")
    world = root.find("worldbody")
    for b in world.findall("body"):
        if b.get("name") != "pelvis":
            world.remove(b)
    world.find("geom[@name='floor']").set("size", "12 12 .05")
    for s, side in [(1, "left"), (-1, "right")]:
        pad = world.find(f".//geom[@name='{side}_pad']")
        pad.set(
            "size",
            ".053 .026 .039" if bagging and side == "right" else ".053 .026 .029",
        )
        pad.set(
            "pos",
            vec([0.105, -s * 0.049, -0.010 if bagging and side == "right" else 0]),
        )
    original = {e.get("joint"): e for e in walk.find("actuator")}
    for a in root.find("actuator"):
        n = a.get("joint")
        if any(k in n for k in ("hip", "ankle", "knee")):
            a.attrib.update(kp=original[n].get("kp"), kv=original[n].get("kv"))
    spacing = shelf.SPACING if shelf else SEP
    templates = {
        tag: list(root.find(tag))
        for tag in ("worldbody", "actuator", "contact", "sensor")
    }
    for i in range(1, len(tickets)):
        import copy

        for tag in ("worldbody", "actuator", "contact", "sensor"):
            for n in templates[tag]:
                if tag == "worldbody" and n.tag != "body":
                    continue
                b = copy.deepcopy(n)
                if tag == "worldbody":
                    b.set("pos", vec([0, i * spacing, 0.78]))
                for e in b.iter():
                    for k in ("name", "joint", "site", "body1", "body2"):
                        if e.get(k):
                            e.set(k, px(i) + e.get(k))
                root.find(tag).append(b)
    for i, o in enumerate(tickets):
        p = px(i)

        def body(name, x, y, z, p=p, i=i):
            return ET.SubElement(
                world, "body", name=p + name, pos=vec((x, y + spacing * i, z))
            )

        def slide(b, name, axis, p=p):
            ET.SubElement(
                b, "joint", name=p + name, type="slide", axis=axis, damping="60"
            )
            ET.SubElement(
                root.find("actuator"),
                "position",
                name=p + name,
                joint=p + name,
                kp="1400",
                kv="46",
            )

        def box(b, name, center, half, mass, color, p=p, **kw):
            return part(
                b,
                p + name,
                center,
                half,
                color,
                mass=str(mass),
                solref=".006 1",
                solimp=".96 .99 .001",
                **kw,
            )

        red = ".85 .08 .04 1"
        green = ".04 .42 .25 1"
        yellow = ".98 .61 .04 1"
        start_y = 0 if bagging or shelf else -OFFSET
        feed = body("feed", X, start_y, Z)
        if not shelf:
            slide(feed, "supply", "0 1 0")
        box(feed, "deck", (0, 0, -0.017), (0.114, 0.159, 0.017), 2, red)
        box(feed, "stem", (0, 0, -0.40), (0.059, 0.06, 0.366), 1, red)
        guest = body("guest", o["dest"] + 0.385, shelf.AISLE if shelf else 0, 0.808)
        if not shelf:
            slide(guest, "collect", "1 0 0")
        box(guest, "tray", (0, 0, -0.018), (0.216, 0.286, 0.018), 2, green)
        b = body("basket", X, start_y, Z + H + 0.0001)
        ET.SubElement(b, "freejoint", name=p + "cargo")
        box(b, "bottom", (0, 0, -H + 0.005), (D, W, 0.005), 0.10, yellow)
        for s in (-1, 1):
            box(
                b,
                "wall" + str(s),
                (s * (D - 0.004), 0, 0.005),
                (0.004, W, H - 0.005),
                0.035,
                green,
            )
            box(
                b,
                "end" + str(s),
                (0, s * (W - 0.005), 0.005),
                (D - 0.008, 0.005, H - 0.005),
                0.045,
                green,
            )
            box(
                b,
                "lip" + str(s),
                (0, s * (W + 0.009), H - 0.007),
                (D, 0.009, 0.007),
                0.015,
                yellow,
            )
        if shelf:
            shelf.install(root, body, box, b, o, p)
            continue
        if bagging:
            from .thaila import workstation

            workstation(slide, box, body, b, o, p)
            continue
        for j, item in enumerate(o["slots"]):
            row = -OFFSET + (j - 2) * 0.043
            for sign, side in [(-1, "a"), (1, "b")]:
                name = side + str(j)
                gate = body(name, X + sign * 0.027, row, Z + 0.203)
                slide(gate, "gate" + name, vec([sign, 0, 0]))
                box(
                    gate,
                    "rail" + name,
                    (0, 0, 0),
                    (0.026, 0.020, 0.005),
                    0.20,
                    red,
                    priority="2",
                    friction=".001 .0001 .0001",
                )
            u = body(f"item{j}", X, row, Z + 0.264)
            ET.SubElement(u, "freejoint", name=p + f"product{j}")
            box(
                u,
                f"pack{j}",
                (0, 0, 0),
                (0.046, 0.018, 0.055),
                item["kg"],
                [red, yellow, green][j % 3],
            )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def arms(m, clear):
    k = Balance(m)
    k.k.qpos[:7] = [0, 0, 0.745, 1, 0, 0, 0]
    k.k.qpos[19:22] = 0
    poses = []
    for x, y, z in [
        (0.344, 0.245, 1.106),
        (0.395, 0.25, 0.894),
        (0.395, 0.183, 0.895),
        (0.327, 0.183, 1.02),
        (0.37, 0.183, 0.937),
        (0.385, 0.25, 0.934),
        (0.32, 0.305, 1.00) if clear else (0.32, 0.25, 1.00),
    ]:
        k.arms_ik(0, x - 0.106, y, z, 32)
        poses.append(k.k.qpos[22:50].copy())
    return np.array(poses)


class Policy:
    def __init__(self, m, tickets, clear):
        import onnxruntime as ort

        fetch()
        config = json.loads(Path(".cache/model_config.json").read_text())
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self.net = ort.InferenceSession(
            ".cache/walker.onnx", opt, providers=["CPUExecutionProvider"]
        )
        self.inp = self.net.get_inputs()[0].name
        names = config["joint_names"]
        self.rest, self.scale = [
            np.array([config[k][n] for n in names], np.float32)
            for k in ("default_joint_pos", "action_scales")
        ]
        self.arms = arms(m, clear)
        self.clear = clear
        self.prev = np.zeros((len(tickets), 29), np.float32)
        self.tickets = tickets
        self.qi = np.array(
            [
                [m.joint(px(i) + n).qposadr[0] for n in names]
                for i in range(len(tickets))
            ]
        )
        self.vi = np.array(
            [[m.joint(px(i) + n).dofadr[0] for n in names] for i in range(len(tickets))]
        )
        self.ui = np.array(
            [[m.actuator(px(i) + n).id for n in names] for i in range(len(tickets))]
        )
        self.early = np.array(
            [
                m.joint(px(i) + "floating_base_joint").qposadr[0]
                for i in range(len(tickets))
            ]
        )
        self.vel = np.array(
            [
                m.joint(px(i) + "floating_base_joint").dofadr[0]
                for i in range(len(tickets))
            ]
        )
        self.upper = np.array([m.actuator(m.joint(j + 16).name).id for j in range(28)])
        self.stop = [None] * len(tickets)
        self.packed = [None] * len(tickets)
        self.lifted = [None] * len(tickets)
        self.collected = [None] * len(tickets)

    def init(self, m, d):
        d.qpos[self.qi] = self.rest
        for q in self.early:
            d.qpos[q + 2] = 0.76
            d.qpos[q + 22 : q + 50] = self.arms[0]
        mj.mj_forward(m, d)

    def prep(self, m, d, t, mon, i, o, p):
        a = t - o["arrival"] - PACK
        for j, item in enumerate(o["slots"]):
            if item["id"] in [v["id"] for v in o["items"]]:
                for side in ("a", "b"):
                    d.actuator(p + "gate" + side + str(j)).ctrl[0] = 0.083 * ease(
                        (a + PACK - j * 0.094) / 0.165
                    )
        if a >= -1.34 and self.packed[i] is None and mon[i].correct(d):
            self.packed[i] = t
        if self.packed[i] is None:
            a = -PACK
        else:
            a = t - self.packed[i] - 1.34
        return a

    def act(self, m, d, t, mon):
        for i, o in enumerate(self.tickets):
            p = px(i)
            q, v = self.early[i], self.vel[i]
            R = d.body(p + "pelvis").xmat.reshape(3, 3)
            a = self.prep(m, d, t, mon, i, o, p)
            if a >= 1.72 and self.lifted[i] is None and mon[i].ready(d):
                self.lifted[i] = t
            x, y = d.qpos[q : q + 2]
            err = np.array([o["dest"] - x, i * SEP - y])
            local = R[:2, :2].T @ err
            cmd = [0, 0, 0]
            if self.lifted[i] and t - self.lifted[i] > 0.58 and self.stop[i] is None:
                if np.linalg.norm(err) < 0.085:
                    self.stop[i] = t
                else:
                    cmd = [
                        np.clip(1.85 * local[0], -0.2, o["speed"]),
                        np.clip(1.8 * local[1], -0.2, 0.2),
                        np.clip(-2 * np.arctan2(R[1, 0], R[0, 0]), -0.4, 0.4),
                    ]
            angles = d.qpos[self.qi[i]] - self.rest
            rates = d.qvel[self.vi[i]]
            angles[15:] = 0
            rates[15:] = 0
            obs = np.concatenate(
                [
                    R.T @ d.qvel[v : v + 3],
                    d.qvel[v + 3 : v + 6],
                    -R[2],
                    angles,
                    rates,
                    self.prev[i],
                    cmd,
                ]
            ).astype(np.float32)
            self.prev[i] = self.net.run(None, {self.inp: obs[None]})[0][0]
            target = self.rest + self.scale * self.prev[i]
            d.ctrl[self.ui[i, :15]] = target[:15]
            d.ctrl[self.ui[i, 12:15]] = 0
            b = t - self.stop[i] if self.stop[i] else -1
            times = [
                a / 0.55,
                (a - 0.58) / 0.38,
                (a - 1.1) / 0.65,
                (b - 0.7) / 0.72,
                (b - 1.58) / 0.46,
                (b - 2.1) / 0.45,
            ]
            pose = self.arms[0] + np.array([ease(f) for f in times]) @ np.diff(
                self.arms, axis=0
            )
            inds = self.upper + i * 43
            d.ctrl[inds] = (
                pose + d.qfrc_bias[v + 21 : v + 49] / m.actuator_gainprm[inds, 0]
            )
            d.actuator(p + "supply").ctrl[0] = OFFSET * (
                ease((a + 1.34) / 1.15)
                - (ease((t - self.lifted[i]) / 0.55) if self.lifted[i] else 0)
            )
            if self.clear:
                # Wait until both pads are outside the swept volume of the loaded tray.
                center = d.xpos[mon[i].bin, 1]
                gap = (
                    min(
                        d.geom_xpos[mon[i].pads[0], 1] - center,
                        center - d.geom_xpos[mon[i].pads[1], 1],
                    )
                    - 0.026
                )
                clear = (
                    b >= 2.78
                    and gap > W + 0.035
                    and mon[i].released >= 140
                    and d.xmat[mon[i].bin, 8] > 0.97
                )
            else:
                clear = b >= 2.32 and mon[i].released >= 40
            if clear and self.collected[i] is None and mon[i].correct(d):
                self.collected[i] = t
            if self.collected[i]:
                d.actuator(p + "collect").ctrl[0] = 0.48 * ease(
                    (t - self.collected[i]) / 0.95
                )


class Monitor:
    def __init__(self, m, o):
        self.order = o
        i = o["lane"] - 1
        p = px(i)
        self.index = i
        self.bin = m.body(p + "basket").id
        self.guest = m.body(p + "guest").id
        self.tray = m.geom(p + "tray").id
        self.root = m.body(p + "pelvis").id
        self.feet = [m.body(p + s + "_ankle_roll_link").id for s in ("left", "right")]
        self.products = [m.body(p + "item" + str(j)).id for j in range(5)]
        self.wanted = sorted(s["id"] for s in o["items"])
        self.ids = [s["id"] for s in o["slots"]]
        self.pads = [m.geom(p + s + "_pad").id for s in ("left", "right")]
        self.released = 0
        self.pad_ticks = 0
        self.carry_ticks = 0
        self.floor = False
        self.min_z = 2
        self.low_k = 0
        self.steps = []
        self.off = [0, 0]
        self.last_x = [0, 0]
        self.lift = 0
        self.deposit = None
        self.on = False
        self.spill = False
        self.cross = False
        self.retouch = None
        self.dist = 0
        self.min_alignment = 1

    def inside(self, d):
        local = (d.xpos[self.products] - d.xpos[self.bin]) @ d.xmat[self.bin].reshape(
            3, 3
        )
        return sorted(
            self.ids[j] for j in np.flatnonzero((abs(local) < [D, W, H]).all(axis=1))
        )

    def correct(self, d):
        return self.inside(d) == self.wanted

    def ready(self, d):
        return self.correct(d) and d.xpos[self.bin, 2] > Z + H + 0.045 and self.on

    def observe(self, d, k, hits):
        x, _, z = d.xpos[self.root]
        if z < self.min_z:
            self.min_z = float(z)
            self.low_k = k
        left, right, floor, tray, touch, bad, cross = hits
        self.on = left and right
        self.cross |= cross
        self.floor |= bad
        if self.deposit is not None and touch and self.retouch is None:
            self.retouch = k / HZ
        self.released = self.released + 1 if tray and not touch else 0
        if self.released == 40 and self.deposit is None:
            self.deposit = k / HZ
        carried = self.on and not tray and d.xpos[self.bin, 2] > Z + H + 0.035
        if carried:
            self.lift = max(self.lift, float(d.xpos[self.bin, 2] - Z - H))
            self.dist = max(self.dist, float(x))
        if (
            x > 0.15
            and self.deposit is None
            and not tray
            and x < self.order["dest"] - 0.16
        ):
            self.carry_ticks += 1
            self.pad_ticks += int(self.on)
            self.min_alignment = min(self.min_alignment, float(d.xmat[self.bin, 8]))
        if self.lift and k % 8 == 0 and not self.correct(d):
            self.spill = True
        for j, foot in enumerate(self.feet):
            if not floor[j]:
                if self.off[j] == 0:
                    self.last_x[j] = float(d.xpos[foot, 0])
                self.off[j] += 1
            else:
                if (
                    self.off[j] >= 32
                    and d.xpos[foot, 0] - self.last_x[j] > 0.06
                    and carried
                ):
                    self.steps.append(j)
                self.off[j] = 0

    def finish(self, d):
        o = self.order
        present = self.inside(d)
        delta = d.xpos[self.bin] - d.xpos[self.guest]
        checks = {
            "items": present == self.wanted and not self.spill,
            "lifted": self.lift > 0.045,
            "carried": self.dist > 2
            and self.steps.count(0) >= 2
            and self.steps.count(1) >= 2,
            "upright": self.min_z > 0.61 and d.xmat[self.bin, 8] > 0.97,
            "clear": not self.floor and not self.cross,
            "released": self.released >= HZ // 2,
            "collected": d.xpos[self.guest, 0] - o["dest"] - 0.385 > 0.45
            and np.all(abs(delta[:2]) < [0.153, 0.175]),
        }
        return {
            "order": o["order"],
            "guest": o["guest"],
            "lane": o["lane"],
            "requested": self.wanted,
            "received": present if checks["collected"] else [],
            "checks": {key: bool(v) for key, v in checks.items()},
            "steps": len(self.steps),
            "carry_m": round(self.dist, 3),
            "lift_cm": round(self.lift * 100, 2),
            "both_pads_pct": round(100 * self.pad_ticks / max(1, self.carry_ticks), 1),
            "tilt_deg": round(
                float(np.degrees(np.arccos(np.clip(self.min_alignment, -1, 1)))), 2
            ),
            "release_at": self.deposit,
            "retouch_at": self.retouch,
            "min_pelvis_cm": round(self.min_z * 100, 3),
            "lowest_at": self.low_k / HZ,
            "final_basket_deg": round(
                float(np.degrees(np.arccos(np.clip(d.xmat[self.bin, 8], -1, 1)))), 3
            ),
            "passed": bool(all(checks.values())),
        }


def contact_map(m, mon):
    lane = np.full(m.nbody, -1, int)
    labels = [""] * m.nbody
    for r in mon:
        for j in range(r.root, r.root + 44):
            lane[j] = r.index
            labels[j] = "robot"
        for j in [r.bin, *r.products, r.guest]:
            lane[j] = r.index
        labels[r.bin] = "bin"
        for j in r.products:
            labels[j] = "item"
        for j in range(2):
            labels[r.feet[j]] = "foot" + str(j)
    labels[0] = "floor"
    return [(int(lane[j]), labels[j]) for j in m.geom_bodyid]


def observe(d, k, mon, mapper):
    hits = [[False, False, [False, False], False, False, False, False] for _ in mon]
    for a, b in d.contact.geom.tolist():
        i, u = mapper[a]
        j, v = mapper[b]
        if i >= 0 and j >= 0 and i != j:
            hits[i][6] = hits[j][6] = True
        if i == j and i >= 0 and hasattr(mon[i], "contact"):
            if u == "item" and v == "robot":
                mon[i].contact(d, k, a, b)
            if v == "item" and u == "robot":
                mon[i].contact(d, k, b, a)
        if v == "floor" or v == "bin" and u != "floor":
            i, j, u, v, a, b = j, i, v, u, b, a
        if u == "floor" and j >= 0:
            if v.startswith("foot"):
                hits[j][2][int(v[-1])] = True
            elif v in ("robot", "item", "bin"):
                hits[j][5] = True
        if u == "bin":
            if b == mon[i].tray:
                hits[i][3] = True
            if v == "robot":
                hits[i][4] = True
                for side, pad in enumerate(mon[i].pads):
                    if pad == b:
                        hits[i][side] = True
    for r, h in zip(mon, hits):
        r.observe(d, k, h)


class SimulationReset(RuntimeError):
    """The integrator reset a scene. No order in that scene can be scored."""


def run(
    seed=42,
    out=None,
    replay=None,
    short=False,
    live=False,
    baseline=False,
    bagging=False,
    no_sweep=False,
    spaced=False,
):
    from core.record import dump

    if replay:
        meta = json.loads((replay / "meta.json").read_text())
        tickets = meta["tickets"]
        recorded = np.load(replay / "controls.npz")
        seed = meta["seed"]
        bagging = meta.get("bagging", False)
    else:
        tickets = plan(seed)
        bagging = bagging or spaced
    if baseline and bagging:
        raise ValueError("Use --baseline only for the original basket experiment")
    if no_sweep and not bagging:
        raise ValueError("--no-sweep needs --bagging")
    if bagging:
        from .thaila import SECONDS, BagMonitor, BagPolicy, order_stock

        if not replay:
            order_stock(tickets, spaced)
    m = model(tickets, bagging)
    d = mj.MjData(m)
    if replay:
        d.qpos[:] = recorded["start"]
        stream = recorded["ctrl"]
        mj.mj_forward(m, d)
    else:
        pol = (BagPolicy if bagging else Policy)(m, tickets, not baseline)
        if bagging:
            pol.active = not no_sweep
        pol.init(m, d)
    start = d.qpos.copy()
    mon = [(BagMonitor if bagging else Monitor)(m, o) for o in tickets]
    mapper = contact_map(m, mon)
    assert m.neq == 0 and not m.body_gravcomp.any() and m.nmocap == 0
    view = None
    if live:
        from .checkout_view import Live

        view = Live(m, tickets)
    controls = []
    frames = []
    duration = SECONDS if bagging else T
    for k in range(duration * HZ):
        if k % (HZ // RATE) == 0:
            if replay:
                d.ctrl[:] = stream[k // (HZ // RATE)]
            else:
                pol.act(m, d, k / HZ, mon)
            controls.append(d.ctrl.copy())
        mj.mj_step(m, d)
        if abs(d.time - (k + 1) / HZ) > 1e-6:
            raise SimulationReset(f"MuJoCo clock reset at {k / HZ:.4f} seconds")
        assert not d.qfrc_applied.any() and not d.xfrc_applied.any()
        observe(d, k, mon, mapper)
        if view and k % 10 == 0:
            view.update(d, mon, k / HZ)
        if out and not short and k % 10 == 0:
            frames.append(
                (
                    d.xpos.copy(),
                    d.xquat.copy(),
                    [r.on for r in mon],
                    [r.released > 0 for r in mon],
                    [len(r.steps) for r in mon],
                )
            )
    if view:
        view.close()
    assert abs(d.time - duration) < 1e-6 and np.isfinite(d.qpos).all()
    results = [r.finish(d) for r in mon]
    if replay:
        np.testing.assert_allclose(d.qpos, recorded["end"], atol=1e-7, rtol=1e-7)
        assert results == meta["results"]
        print("Verified controls, final pose and scores", seed)
    else:
        for i, o in enumerate(tickets):
            o["events"] = {
                "packed": pol.packed[i],
                "lifted": pol.lifted[i],
                "arrived": pol.stop[i],
                "collect": pol.collected[i],
            }
        meta = {
            "seed": seed,
            "controller": "initial" if baseline else "clearance",
            "world": "kirana",
            "service": True,
            "hz": HZ,
            "tickets": tickets,
            "results": results,
            "body_names": [m.body(i).name for i in range(45)],
            "names": [m.body(i).name for i in range(m.nbody)],
            "mujoco": mj.__version__,
        }
    if bagging and not replay:
        meta.update(
            bagging=True,
            controller="no-sweep" if no_sweep else "thaila",
            seconds=duration,
        )
    receipts = checkout(meta)
    if out:
        out.mkdir(exist_ok=True, parents=True)
        dump(out / "meta.json", meta)
        dump(out / "receipts.json", receipts)
        np.savez_compressed(
            out / "controls.npz", start=start, ctrl=controls, end=d.qpos
        )
        if not short:
            x, q, pads, received, steps = map(np.array, zip(*frames))
            np.savez_compressed(
                out / "trajectories.npz",
                xpos=x[:, :45],
                xquat=q[:, :45],
                all_xyz=x,
                all_quat=q,
                pads=pads,
                received=received,
                steps=steps,
            )
    for receipt in receipts:
        names = ", ".join(v["name"] for v in receipt["items"])
        print(
            f"G1-{receipt['lane']}  #{receipt['order']}  {receipt['guest']} | {names} | {receipt['status']}  Rs {receipt['simulation_rupees']}"
        )
    container = "bags" if bagging else "baskets"
    print(
        f"Checked {len(receipts)} {container}, {sum(r['delivered'] for r in receipts)} accepted. Simulation only."
    )
    if out:
        print(f"Saved to {out}")
    return meta


if __name__ == "__main__":
    import secrets

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--replay", type=Path)
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--bagging", action="store_true")
    ap.add_argument(
        "--spaced",
        action="store_true",
        help="Use thaila mode with the wider tray spacing",
    )
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--short", action="store_true")
    args = ap.parse_args()
    if args.seed is None:
        args.seed = secrets.randbelow(9000) + 1000
    if not args.out and not args.replay:
        mode = "initial" if args.baseline else "clearance"
        if args.bagging:
            mode = "thaila"
        if args.spaced:
            mode = "spaced"
        if args.no_sweep:
            mode += "-control"
        args.out = Path(f"runs/kirana/service-{args.seed}-{mode}")
    print("Running", args.replay or args.seed, flush=True)
    run(**vars(args))

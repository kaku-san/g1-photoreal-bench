"""Shelf pickup with a tool-equipped G1. All goods, feet and bags use dynamic contact."""

import itertools
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from policies.wbc_balance import Balance, ease
from worlds.warehouse.stage import part, vec

from .counter import price_inr
from .service import HZ, RATE, Policy, X, model, plan, px

SPACING = 2.32
AISLE = 0.89
RACK = 0.832
SLOTS = [(0.319, -0.391), (0.495, -0.391), (0.354, -0.539)]
CYCLE = 4.0
TOOL = np.array([0.123, -0.044, -0.109])


def orders(seed, n=5):
    rng = np.random.default_rng(seed + 92)
    tickets = plan(seed)[:n]
    for o in tickets:
        o["items"] = o["items"][:2]
        o["slots"] = o["items"] + [
            next(u for u in o["slots"] if u["id"] not in [q["id"] for q in o["items"]])
        ]
        rng.shuffle(o["slots"])
        o["total"] = price_inr(o["items"])
        o["speed"] = 0.59
    return tickets


def install(root, body, box, b, o, p):
    if not p:
        from pathlib import Path

        assets = root.find("asset")
        for key in ["sign", *map(str, range(8))]:
            image = Path(__file__).parent / "art" / (key + ".png")
            ET.SubElement(
                assets,
                "texture",
                name="shop" + key,
                type="2d",
                file=str(image.resolve()),
            )
            ET.SubElement(
                assets,
                "material",
                name="shop" + key,
                texture="shop" + key,
                specular=".02",
            )
    shelf = body("shelf", 0.405, -0.466, RACK)
    box(shelf, "board", (0, 0, -0.014), (0.205, 0.123, 0.014), 2, ".47 .23 .078 1")
    box(shelf, "base", (0, -0.07, -0.43), (0.188, 0.086, 0.401), 2, ".023 .31 .204 1")
    for j, ((x, y), item) in enumerate(zip(SLOTS, o["slots"], strict=True)):
        u = body("item" + str(j), x, y, RACK + 0.0341)
        ET.SubElement(u, "freejoint", name=p + f"sku{j}")
        box(
            u,
            f"pack{j}",
            (0, 0, 0),
            (0.026, 0.029, 0.034),
            item["kg"],
            [".9 .13 .05 1", ".03 .41 .23 1", ".97 .62 .012 1"][j],
            friction="1 .005 .0001",
            condim="4",
        )
    for g in b.findall("geom"):
        g.set("rgba", ".80 .54 .245 1")
    for s in (-1, 1):
        for y in [-0.065, 0.065]:
            part(
                b,
                p + f"web{s}_{y}",
                (0.076 * s, y, 0.017),
                (0.003, 0.006, 0.047),
                ".02 .27 .18 1",
                contype="0",
                conaffinity="0",
                mass="0",
            )
        part(
            b,
            p + f"strap{s}",
            (0.076 * s, 0, -0.026),
            (0.003, 0.065, 0.005),
            ".02 .27 .18 1",
            contype="0",
            conaffinity="0",
            mass="0",
        )
    wrist = root.find(f".//body[@name='{p}right_wrist_yaw_link']")

    def motor(parent, name, pos, axis, limit, kp, kv):
        node = ET.SubElement(parent, "body", name=p + name, pos=vec(pos))
        ET.SubElement(
            node,
            "joint",
            name=p + name,
            type="slide",
            axis=axis,
            range=limit,
            limited="true",
            armature=".012",
            damping="1",
        )
        ET.SubElement(
            root.find("actuator"),
            "position",
            name=p + name,
            joint=p + name,
            kp=str(kp),
            kv=str(kv),
        )
        return node

    mount = motor(wrist, "tool", (0.123, -0.044, 0), "0 0 1", "0 .12", 2200, 26)
    part(
        mount,
        p + "rail",
        (0, 0, -0.058),
        (0.078, 0.018, 0.009),
        ".94 .44 .035 1",
        mass=".052",
    )
    # Visible support and telescoping stem. These pieces have no collision mass.
    part(
        wrist,
        p + "bracket",
        (0.096, -0.035, 0.01),
        (0.044, 0.029, 0.015),
        ".95 .46 .055 1",
        mass="0",
        contype="0",
        conaffinity="0",
    )
    part(
        mount,
        p + "rod",
        (0, 0, -0.006),
        (0.013, 0.013, 0.056),
        ".50 .57 .63 1",
        mass="0",
        contype="0",
        conaffinity="0",
    )
    for s in (-1, 1):
        f = motor(
            mount, "jaw" + str(s), (0.063 * s, 0, 0), f"{-s} 0 0", "0 .046", 690, 6
        )
        part(
            f,
            p + f"tip{s}",
            (0, 0, -0.098),
            (0.007, 0.026, 0.034),
            ".08 .13 .14 1",
            mass=".026",
            priority="2",
            condim="4",
            friction="1.65 .008 .001",
            solref=".006 1",
        )
        for other in wrist.findall(".//body"):
            if "right_hand" in other.get("name"):
                ET.SubElement(
                    root.find("contact"),
                    "exclude",
                    body1=f.get("name"),
                    body2=other.get("name"),
                )
        ET.SubElement(
            root.find("contact"),
            "exclude",
            body1=f.get("name"),
            body2=wrist.get("name"),
        )


def make(tickets):
    return model(tickets, shelf=sys.modules[__name__])


class Driver(Policy):
    def __init__(self, m, tickets):
        super().__init__(m, tickets, True)
        clear = Balance(m)
        clear.k.qpos[:7] = [0, 0, 0.745, 1, 0, 0, 0]
        clear.k.qpos[19:22] = 0
        clear.k.qpos[22:50] = self.arms[4]
        for j, coords in [(5, (0.272, 0.284, 0.94)), (6, (0.178, 0.36, 1.102))]:
            clear.arms_ik(0, *coords, 32)
            self.arms[j] = clear.k.qpos[22:50]
        self.armids = [self.upper + i * 43 for i in range(len(tickets))]
        self.approach = [None] * len(tickets)
        self.route = [0] * len(tickets)
        self.path = [
            [
                (j, u)
                for u in o["items"]
                for j, v in enumerate(o["slots"])
                if v["id"] == u["id"]
            ]
            for o in tickets
        ]
        self.ik = Balance(m)
        self.ik.k.qpos[:7] = [0, 0, 0.755, 1, 0, 0, 0]
        self.ik.k.qpos[19:22] = 0
        self.last = [None] * len(tickets)
        self.grips = [None] * len(tickets)
        self.abort = [False] * len(tickets)

    def init(self, m, d):
        super().init(m, d)
        for i, q in enumerate(self.early):
            d.qpos[q] = -1.45
            d.joint(px(i) + "tool").qpos[0] = 0.108
        mj.mj_forward(m, d)

    def walk(self, m, d, i, goal, limit):
        q, v = self.early[i], self.vel[i]
        R = d.body(px(i) + "pelvis").xmat.reshape(3, 3)
        pos = d.qpos[q : q + 2]
        cmd = [0, 0, 0]
        if goal is not None:
            dx, dy = R[:2, :2].T @ (np.array(goal) - pos)
            cmd = [
                np.clip(1.95 * dx, -0.32, limit),
                np.clip(2 * dy, -0.59, 0.59),
                np.clip(-2 * np.arctan2(R[1, 0], R[0, 0]), -0.4, 0.4),
            ]
        angles = d.qpos[self.qi[i]] - self.rest
        rates = d.qvel[self.vi[i]]
        angles[15:] = rates[15:] = 0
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
        d.ctrl[self.ui[i, :15]] = (self.rest + self.scale * self.prev[i])[:15]
        d.ctrl[self.ui[i, 12:15]] = 0

    def aim(self, d, i, point):
        k = self.ik
        q = self.early[i]
        k.k.qpos[:7] = d.qpos[q : q + 7]
        k.k.qpos[19:22] = d.qpos[q + 19 : q + 22]
        k.k.qpos[1] -= i * SPACING
        k.k.qpos[36:43] = (
            self.last[i] if self.last[i] is not None else self.arms[0, 14:21]
        )
        # Geometric Jacobian at the grasp center, including wrist rotation.
        from scipy.spatial.transform import Rotation

        w = k.wrists[1]
        m = k.m
        for _ in range(7):
            mj.mj_kinematics(m, k.k)
            mj.mj_comPos(m, k.k)
            R = k.k.xmat[w].reshape(3, 3)
            center = k.k.xpos[w] + R @ TOOL
            mj.mj_jac(m, k.k, k.jac[:3], k.jac[3:], center, w)
            J = k.jac[:, 35:42].copy()
            weight = 0.025 if point[1] > -0.218 else 0.085
            J[3:] *= weight
            err = np.r_[point - center, weight * Rotation.from_matrix(R.T).as_rotvec()]
            lo, hi = m.jnt_range[30:37].T.copy()
            lo[4:] = [-0.96, -1.17, -0.53]
            hi[4:] = [0.96, 1.17, 0.53]
            angles = k.k.qpos[36:43]
            for _ in range(7):
                dq = J.T @ np.linalg.solve(J @ J.T + 0.0006 * np.eye(6), err)
                blocked = ((angles <= lo + 0.003) & (dq < 0)) | (
                    (angles >= hi - 0.003) & (dq > 0)
                )
                if not np.any(blocked):
                    break
                J[:, blocked] = 0

            k.k.qpos[36:43] = np.clip(
                k.k.qpos[36:43] + dq.clip(-0.105, 0.105), lo + 0.002, hi - 0.002
            )
        self.last[i] = k.k.qpos[36:43].copy()
        return self.last[i]

    def grips_for(self, m, d, i):
        q = self.early[i]
        k = Balance(m)
        k.k.qpos[:7] = d.qpos[q : q + 7]
        k.k.qpos[19:22] = d.qpos[q + 19 : q + 22]
        bag = d.body(px(i) + "basket").xpos
        k.k.qpos[:2] -= bag[:2]
        k.k.qpos[22:50] = self.arms[0]
        path = self.arms.copy()
        for j, y, z in [(0, 0.245, 1.066), (1, 0.245, 0.895), (2, 0.181, 0.895)]:
            k.arms_ik(0, -0.105, y, z, 45)
            path[j] = k.k.qpos[22:50]
        return path

    def act(self, m, d, t):
        for i, o in enumerate(self.tickets):
            p = px(i)
            v = self.vel[i]
            y = SPACING * i
            pos = d.body(p + "pelvis").xpos
            goal = None
            pose = self.arms[0].copy()
            reach = 0.108
            close = 0
            if t >= o["arrival"] and self.approach[i] is None:
                goal = (-0.08, y)
                if pos[0] > -0.147:
                    self.approach[i] = t
                    goal = None
            if self.approach[i] is not None:
                a = t - self.approach[i] - 0.85
                if 0 <= a < len(self.path[i]) * CYCLE:
                    index = int(a / CYCLE)
                    j, _item = self.path[i][index]
                    f = a - index * CYCLE
                    x, yy = SLOTS[j]
                    g = np.array([x, yy, RACK + 0.029])
                    h = g + [0, 0, 0.192]
                    dest = np.array([X, -0.031, 1.025])
                    above = np.array([X, -0.158, 1.102])
                    a0 = np.array([0.36, -0.31, 1.095])
                    knots = [
                        (0, a0),
                        (0.60, h),
                        (1.18, g),
                        (1.57, g),
                        (2.18, h),
                        (2.54, above),
                        (2.98, dest),
                        (3.31, dest),
                        (3.68, above),
                        (4, a0),
                    ]
                    pt = knots[0][1].copy()
                    for (u, r), (w, s) in itertools.pairwise(knots):
                        pt += ease((f - u) / (w - u)) * (s - r)
                    reach = 0.108 * (1 - ease(f / 0.56) + ease((f - 3.57) / 0.42))
                    if 3.05 <= f < 3.07:
                        delta = d.body(p + f"item{j}").xpos - d.body(p + "basket").xpos
                        if (
                            abs(delta[0]) > 0.062
                            or abs(delta[1]) > 0.109
                            or delta[2] < 0.086
                        ):
                            self.abort[i] = True
                    close = 0.037 * (ease((f - 1.24) / 0.225) - ease((f - 3.05) / 0.18))
                    pose[14:21] += (
                        (self.aim(d, i, pt) - pose[14:21])
                        * ease(f / 0.51)
                        * ease((4 - f) / 0.45)
                    )
                if a >= len(self.path[i]) * CYCLE and self.packed[i] is None:
                    contents = local_contents(
                        d,
                        m.body(p + "basket").id,
                        [m.body(p + f"item{j}").id for j in range(3)],
                    )
                    if not self.abort[i] and contents == {j for j, _ in self.path[i]}:
                        self.packed[i] = t
                if self.packed[i] is not None:
                    h = t - self.packed[i] - 0.62
                    bag = d.body(p + "basket").xpos
                    if h >= 1.85 and self.lifted[i] is None and bag[2] > 0.927:
                        self.lifted[i] = t
                    if (
                        self.lifted[i]
                        and t - self.lifted[i] > 0.6
                        and self.stop[i] is None
                    ):
                        if pos[1] - y > AISLE - 0.093:
                            self.route[i] = 1
                        goal = (o["dest"] if self.route[i] else 0, y + AISLE)
                        if np.linalg.norm(pos[:2] - goal) < 0.087:
                            self.stop[i] = t
                            goal = None
                    b = t - self.stop[i] if self.stop[i] else -1
                    times = [
                        h / 0.55,
                        (h - 0.58) / 0.38,
                        (h - 1.1) / 0.65,
                        (b - 0.7) / 0.72,
                        (b - 1.58) / 0.46,
                        (b - 2.1) / 0.45,
                    ]
                    if self.grips[i] is None:
                        self.grips[i] = self.grips_for(m, d, i)
                    path = self.grips[i] if self.grips[i] is not None else self.arms
                    pose = (
                        self.arms[0]
                        + (path[0] - self.arms[0]) * ease((h + 0.58) / 0.53)
                        + np.array([ease(z) for z in times]) @ np.diff(path, axis=0)
                    )
            if self.abort[i]:
                # Stop before releasing a misplaced packet. Hold the last actuator targets.
                self.walk(m, d, i, None, 0.6)
                continue
            self.walk(m, d, i, goal, 0.6)
            ids = self.armids[i]
            d.ctrl[ids] = (
                pose + d.qfrc_bias[v + 21 : v + 49] / m.actuator_gainprm[ids, 0]
            )
            for name, cmd in [("tool", reach), ("jaw-1", close), ("jaw1", close)]:
                d.actuator(p + name).ctrl[0] = cmd


DURATION = 28


def local_contents(d, bag, products):
    rel = (d.xpos[products] - d.xpos[bag]) @ d.xmat[bag].reshape(3, 3)
    return set(np.flatnonzero((abs(rel) < [0.073, 0.124, 0.075]).all(axis=1)).tolist())


class Audit:
    """Score only observed, ordered physical events. Controller milestones earn no credit."""

    def __init__(self, m, i, o):
        self.o = o
        p = px(i)
        self.bag = m.body(p + "basket").id
        self.root = m.body(p + "pelvis").id
        self.counter = m.body(p + "guest").id
        self.tray = m.geom(p + "tray").id
        self.board = m.geom(p + "board").id
        self.goods = [m.body(p + "item" + str(j)).id for j in range(3)]
        self.skus = [m.geom(p + "pack" + str(j)).id for j in range(3)]
        self.tips = [m.geom(p + "tip" + str(s)).id for s in [-1, 1]]
        self.pads = [m.geom(p + s + "_pad").id for s in ["left", "right"]]
        self.wanted = {j for j, u in enumerate(o["slots"]) if u in o["items"]}
        self.events = {
            j: {
                "sku": o["slots"][j]["id"],
                "product": o["slots"][j]["name"],
                "pinch": None,
                "lift": None,
                "in_bag": None,
            }
            for j in sorted(self.wanted)
        }
        self.picked = None
        self.seated = 0
        self.failed = False
        self.last_inside = set()
        self.on_shelf = set()
        self.holding = False
        self.carry = 0.0
        self.min_height = 1.0
        self.walked = False
        self.spare = next(j for j in range(3) if j not in self.wanted)
        self.start = np.array([*SLOTS[self.spare], RACK + 0.034]) + [0, i * SPACING, 0]
        self.max_spare = 0.0

    def sample(self, d, k, contacts, bodies):
        t = k / HZ
        bag = d.xpos[self.bag]
        self.last_inside = local_contents(d, self.bag, self.goods)
        self.min_height = min(self.min_height, float(d.xpos[self.root, 2]))
        self.max_spare = max(
            self.max_spare,
            float(np.linalg.norm(d.xpos[self.goods[self.spare]] - self.start)),
        )
        if d.xpos[self.root, 0] > -0.18:
            self.walked = True
        for j, row in self.events.items():
            if (self.skus[j], self.board) in contacts:
                self.on_shelf.add(j)
            z = d.xpos[self.goods[j], 2]
            pinch = all((self.skus[j], tip) in contacts for tip in self.tips)
            if pinch and j in self.on_shelf and self.walked and row["pinch"] is None:
                row["pinch"] = t
            if (
                pinch
                and row["pinch"] is not None
                and z > RACK + 0.114
                and row["lift"] is None
            ):
                row["lift"] = t
            if (
                j in self.last_inside
                and not pinch
                and row["lift"] is not None
                and row["in_bag"] is None
            ):
                row["in_bag"] = t
        touched = bodies.get(self.bag, set())
        self.holding = all(pad in touched for pad in self.pads)
        loaded = self.last_inside == self.wanted and all(
            r["in_bag"] is not None for r in self.events.values()
        )
        if self.holding and bag[2] > 0.926 and loaded:
            if self.picked is None:
                self.picked = t
            self.carry = max(self.carry, float(bag[0] - X))
        if self.picked is not None and not loaded:
            self.failed = True
        self.seated = (
            self.seated + 1
            if self.tray in touched
            and not any(
                self.root <= d.model.geom_bodyid[g] <= self.root + 46 for g in touched
            )
            else 0
        )

    def result(self, d):
        delta = d.xpos[self.bag] - d.xpos[self.counter]
        checks = {
            "approach": self.walked,
            "shelf_picks": all(e["in_bag"] is not None for e in self.events.values()),
            "correct_items": self.last_inside == self.wanted and not self.failed,
            "spare_left": self.max_spare < 0.04,
            "two_hand_carry": self.carry > 2,
            "standing": self.min_height > 0.61,
            "released_at_guest": self.seated >= HZ // 2
            and abs(delta[0]) < 0.16
            and abs(delta[1]) < 0.18
            and d.xmat[self.bag, 8] > 0.97,
        }
        return {
            "guest": self.o["guest"],
            "order": self.o["order"],
            "lane": self.o["lane"],
            "picks": list(self.events.values()),
            "bag_lift": self.picked,
            "carry_x_m": round(self.carry, 3),
            "checks": {k: bool(v) for k, v in checks.items()},
            "delivered": bool(all(checks.values())),
            "simulated_rupees": self.o["total"] if all(checks.values()) else 0,
        }


class Shift:
    def __init__(self, seed):
        self.seed = seed
        self.tickets = orders(seed)
        self.m = m = make(self.tickets)
        self.d = d = mj.MjData(m)
        self.driver = Driver(m, self.tickets)
        self.driver.init(m, d)
        self.mon = [Audit(m, i, o) for i, o in enumerate(self.tickets)]
        self.k = 0
        self.bags = {a.bag for a in self.mon}
        self.bodies = m.geom_bodyid.tolist()

        assert not m.neq and not m.nmocap and not m.body_gravcomp.any()
        assert all(
            m.body(px(i) + z).jntnum[0] == 0
            for i in range(5)
            for z in ("shelf", "guest", "feed")
        )

    def step(self):
        d, m = self.d, self.m
        if self.k % (HZ // RATE) == 0:
            self.driver.act(m, d, self.k / HZ)

        mj.mj_step(m, d)
        if abs(d.time - (self.k + 1) / HZ) > 1e-6:
            raise RuntimeError("Physics reset")
        assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
        geoms = set()
        hits = {}
        for a, b in d.contact.geom.tolist():
            geoms.add((a, b))
            geoms.add((b, a))
            u, v = self.bodies[a], self.bodies[b]
            if u in self.bags:
                hits.setdefault(u, set()).add(b)
            if v in self.bags:
                hits.setdefault(v, set()).add(a)
        for r in self.mon:
            r.sample(d, self.k, geoms, hits)
        self.k += 1

    def report(self):
        return {
            "seed": self.seed,
            "seconds": self.k / HZ,
            "mujoco": mj.__version__,
            "tickets": self.tickets,
            "results": [m.result(self.d) for m in self.mon],
        }


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from core.record import dump

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    out = Path("runs/kirana") / f"shelf-{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    s = Shift(a.seed)
    poses = []
    for tick in range(HZ * DURATION):
        s.step()
        if s.k % 20 == 0:
            poses.append(s.d.qpos.copy())
    np.savez_compressed(out / "states.npz", hz=20, qpos=poses)
    dump(out / "shift.json", s.report())

    for row in s.report()["results"]:
        print(
            row["guest"],
            row["delivered"],
            [k for k, v in row["checks"].items() if not v],
        )

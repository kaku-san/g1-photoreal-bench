"""Pack a reusable, stiff-sided kirana shopping bag with the G1's right palm."""

import xml.etree.ElementTree as ET
from itertools import pairwise

import numpy as np

from policies.wbc_balance import Balance, ease

from .counter import bagged_in_sequence
from .service import HZ, OFFSET, Monitor, Policy, X, px

SECONDS = 27
CYCLE = 2.24
Y = -0.237
LEDGE = 0.984
PITCH = 0.155


def order_stock(tickets, spaced=False):
    for o in tickets:
        o["bagging"] = True
        if spaced:
            o["pitch"] = 0.225
        ids = {u["id"] for u in o["items"]}
        o["slots"].sort(key=lambda u: (u["id"] not in ids, -u["kg"]))


def workstation(slide, box, body, b, o, p):
    cloth = ".79 .53 .248 1"
    for g in b.findall("geom"):
        g.set("rgba", cloth)
    # Flat sewn-down webbing is illustrative. The load is carried on the two reinforced ends.
    for s in (-1, 1):
        points = [
            (s * 0.077, y, z)
            for y, z in [
                (-0.076, 0.067),
                (-0.060, -0.036),
                (-0.041, -0.049),
                (0.041, -0.049),
                (0.060, -0.036),
                (0.076, 0.067),
            ]
        ]
        for a, c in pairwise(points):
            ET.SubElement(
                b,
                "geom",
                type="capsule",
                fromto=" ".join(map(str, a + c)),
                size=".004",
                mass="0",
                contype="0",
                conaffinity="0",
                rgba=".03 .23 .14 1",
            )

    for j, item in enumerate(o["slots"]):
        belt = body(f"counter{j}", X + j * o.get("pitch", PITCH), Y, LEDGE)
        slide(belt, f"index{j}", "-1 0 0")
        slide(belt, f"retract{j}", "0 -1 0")
        box(
            belt,
            f"conveyor{j}",
            (0, 0.009, -0.012),
            (0.060, 0.109, 0.012),
            1,
            ".14 .24 .19 1",
            friction=".92 .004 .0001",
        )
        u = body(f"item{j}", X + j * o.get("pitch", PITCH), Y, LEDGE + 0.0122)
        ET.SubElement(u, "freejoint", name=p + f"product{j}")
        for side in (-1, 1):
            ET.SubElement(
                u,
                "geom",
                name=p + f"pack{j}_{side}",
                type="capsule",
                fromto=f"-.017 {side * 0.015} 0 .017 {side * 0.015} 0",
                size=".012",
                mass=str(item["kg"] / 2),
                rgba=[
                    ".77 .12 .02 1",
                    ".9 .44 .05 1",
                    ".04 .38 .27 1",
                    ".12 .18 .8 1",
                    ".84 .28 .55 1",
                ][j],
                friction=".78 .005 .002",
                condim="6",
                solref=".006 1",
            )


class BagPolicy(Policy):
    def __init__(self, m, tickets, clear):
        super().__init__(m, tickets, clear)
        self.active = True
        k = Balance(m)
        k.k.qpos[:7] = [0, 0, 0.745, 1, 0, 0, 0]
        k.k.qpos[19:22] = 0
        # Solve the hand path once. At runtime the waist and walking controller
        # continue to balance the free base as the arm sweeps across the tray.
        self.sweep = []
        for y, z in [
            (0.371, 1.091),
            (0.37, 1.067),
            (0.30, 1.068),
            (0.185, 1.069),
            (0.146, 1.076),
            (0.224, 1.11),
            (0.371, 1.091),
        ]:
            k.arms_ik(0, 0.272 + (0.37 - y) * 0.12, y, z, 30)
            self.sweep.append(k.k.qpos[36:50].copy())
        self.sweep = np.array(self.sweep)

    def prep(self, m, d, t, mon, i, o, p):
        n = len(o["items"])
        a = t - o["arrival"]
        if (
            a > n * CYCLE
            and mon[i].verified()
            and mon[i].correct(d)
            and self.packed[i] is None
        ):
            self.packed[i] = t
        return -1.34 if not self.packed[i] else t - self.packed[i] - 0.5

    def act(self, m, d, t, mon):
        super().act(m, d, t, mon)
        for i, o in enumerate(self.tickets):
            p = px(i)
            a = t - o["arrival"]
            n = len(o["items"])
            idx = min(n - 1, max(0, int(a / CYCLE)))
            phase = a - idx * CYCLE
            # Retract each used tray before indexing the next to X. Remaining
            # stock retracts with the last tray, out of the walking path.
            for j in range(5):
                d.actuator(p + f"index{j}").ctrl[0] = o.get("pitch", PITCH) * sum(
                    (1 if k < j else -1) * ease((a - CYCLE * k - 2.04) / 0.68)
                    for k in range(n - 1)
                )
                d.actuator(p + f"retract{j}").ctrl[0] = 0.39 * ease(
                    (a - CYCLE * min(j, n - 1) - 1.48) / 0.63
                )
            d.actuator(p + "supply").ctrl[0] = -OFFSET * (
                ease((t - self.lifted[i]) / 0.55) if self.lifted[i] else 0
            )
            if self.active and a <= CYCLE * n:
                targets = [
                    (0, self.arms[0, 14:] if idx == 0 else self.sweep[0]),
                    (0.21, self.sweep[0]),
                    (0.63, self.sweep[1]),
                    (0.86, self.sweep[2]),
                    (1.18, self.sweep[3]),
                    (1.34, self.sweep[4]),
                    (1.63, self.sweep[5]),
                    (2.24, self.sweep[6] if idx < n - 1 else self.arms[0, 14:]),
                ]
                pose = targets[0][1].copy()
                for (u, v), (w, z) in pairwise(targets):
                    pose += ease((phase - u) / (w - u)) * (z - v)
                ids = self.upper[14:] + i * 43
                d.ctrl[ids] = (
                    pose
                    + d.qfrc_bias[self.vel[i] + 35 : self.vel[i] + 49]
                    / m.actuator_gainprm[ids, 0]
                )


class BagMonitor(Monitor):
    """Require the right hand to move each pack from the feed to the bag in order."""

    def __init__(self, m, o):
        super().__init__(m, o)
        p = px(self.index)
        self.hand = {
            g
            for g, b in enumerate(m.geom_bodyid)
            if m.body(b).name.startswith(
                (p + "right_hand_", p + "right_wrist_yaw_link")
            )
        }
        self.products_by_geom = {
            g: self.products.index(b)
            for g, b in enumerate(m.geom_bodyid)
            if b in self.products
        }
        self.start = {}
        self.events = {
            v: {"sku": v, "contact_s": None, "entered_s": None, "travel_cm": None}
            for v in self.wanted
        }
        self.sequence = [v for v in self.ids if v in self.wanted]

    def contact(self, d, k, item, hand):
        if hand not in self.hand or self.lift:
            return
        j = self.products_by_geom[item]
        sku = self.ids[j]
        # Do not count incidental brushes against stock waiting upstream.
        if (
            sku in self.events
            and sku not in self.start
            and abs(d.xpos[self.products[j], 0] - X) < 0.057
        ):
            self.events[sku]["contact_s"] = k / HZ
            self.start[sku] = float(d.xpos[self.products[j], 1])

    def observe(self, d, k, hits):
        super().observe(d, k, hits)
        if not self.lift and k % 4 == 0:
            for sku in self.inside(d):
                row = self.events.get(sku)
                if row and row["entered_s"] is None:
                    row["entered_s"] = k / HZ
                    if sku in self.start:
                        body = self.products[self.ids.index(sku)]
                        row["travel_cm"] = round(
                            float(d.xpos[body, 1] - self.start[sku]) * 100, 2
                        )

    def verified(self):
        return bagged_in_sequence(self.order, [self.events[v] for v in self.sequence])

    def finish(self, d):
        r = super().finish(d)
        r["bagging"] = [self.events[v] for v in self.sequence]
        r["checks"]["bagged_by_hand"] = self.verified()
        r["passed"] = all(r["checks"].values())
        return r

"""Check fixed racks, physical packet locations and failed-order accounting."""

import json
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np

from .service import px
from .shelf import DURATION, Audit, local_contents, make, orders

ROOT = Path("results/kirana/shelf")


class ShelfTests(unittest.TestCase):
    def test_two_recorded_shifts(self):
        for seed, count in [(42, 5), (9068, 4)]:
            folder = ROOT / str(seed)
            report = json.loads((folder / "shift.json").read_text())
            tickets = orders(seed)
            self.assertEqual(report["tickets"], tickets)
            m = make(tickets)
            self.assertEqual((m.neq, m.nmocap), (0, 0))
            d = mj.MjData(m)
            with np.load(folder / "states.npz") as f:
                q = f["qpos"]
                self.assertEqual(q.shape, (int(f["hz"]) * DURATION, m.nq))
                self.assertTrue(np.isfinite(q).all())
                d.qpos[:] = q[-1]
            mj.mj_forward(m, d)
            rows = report["results"]
            self.assertEqual(sum(r["delivered"] for r in rows), count)
            for i, (ticket, row) in enumerate(zip(tickets, rows, strict=True)):
                a = Audit(m, i, ticket)
                for name in ["feed", "shelf", "guest"]:
                    self.assertEqual(m.body(px(i) + name).jntnum[0], 0)
                for body in [a.root, a.bag, *a.goods]:
                    self.assertEqual(
                        m.jnt_type[m.body_jntadr[body]], mj.mjtJoint.mjJNT_FREE
                    )
                self.assertEqual(len(a.wanted), 2)
                self.assertEqual(row["delivered"], all(row["checks"].values()))
                if not row["delivered"]:
                    self.assertFalse(row["checks"]["spare_left"])
                    self.assertEqual(row["simulated_rupees"], 0)
                    continue
                self.assertEqual(row["simulated_rupees"], ticket["total"])
                self.assertEqual(local_contents(d, a.bag, a.goods), a.wanted)
                self.assertLess(
                    np.linalg.norm(d.xpos[a.goods[a.spare]] - a.start), 0.04
                )
                self.assertLess(
                    np.linalg.norm((d.xpos[a.bag] - d.xpos[a.counter])[:2]), 0.24
                )
                self.assertEqual(
                    {p["sku"] for p in row["picks"]}, {u["id"] for u in ticket["items"]}
                )
                for p in row["picks"]:
                    self.assertTrue(
                        0 < p["pinch"] < p["lift"] < p["in_bag"] < row["bag_lift"]
                    )

    def test_displaced_spare_invalidates_otherwise_clean_order(self):
        tickets = orders(42)
        m = make(tickets)
        a = Audit(m, 0, tickets[0])
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        d.xpos[a.bag] = d.xpos[a.counter]
        a.seated = 400
        a.walked = True
        a.carry = 2.4
        a.last_inside = a.wanted
        for e in a.events.values():
            e["in_bag"] = 10.0
        self.assertTrue(a.result(d)["delivered"])
        a.max_spare = 0.041
        self.assertFalse(a.result(d)["delivered"])
        self.assertEqual(a.result(d)["simulated_rupees"], 0)

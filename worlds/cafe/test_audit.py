"""Regression tests over one recorded successful trial. Never write to evidence files."""

import json
import os
import unittest
from pathlib import Path

import numpy as np

from core.stress import sample_seed
from policies.heuristic_v2 import CafePolicy
from worlds.cafe.audit import audit_trial


class StressTest(unittest.TestCase):
    def test_paired_stress(self):
        seeds = [sample_seed(i) for i in range(100, 200)]
        self.assertEqual(seeds, [sample_seed(i) for i in range(100, 200)])
        self.assertEqual({s["clutter_count"] for s in seeds}, {2, 3})
        self.assertTrue(all(s["speed"] * s["reverse_speed"] < 0 for s in seeds))
        for s in seeds:
            self.assertTrue(0.12 <= s["mass"] <= 0.42)
            self.assertTrue(0.35 <= s["friction"] <= 1.30)
            self.assertTrue(abs(s["start"][0] - 0.372) <= 0.075)
            self.assertTrue(abs(s["start"][1] + 0.248) <= 0.065)
        self.assertGreater(
            max(s["mass"] for s in seeds) / min(s["mass"] for s in seeds), 3.0
        )

    def test_no_world_required(self):
        policy = CafePolicy()
        self.assertEqual(policy.ik.m.nq, 31)
        self.assertNotIn(
            "item", [policy.ik.m.body(i).name for i in range(policy.ik.m.nbody)]
        )
        for tick in range(336):
            action = policy.act(
                {"rim": np.array([0.354, -0.29, 0.88]) if tick < 80 else None},
                tick / 60,
            )
            self.assertTrue(np.isfinite(action).all())


class EvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(
            os.environ.get("CAFE_EVIDENCE", "runs/worldbench/cafe/smoke/oracle/000")
        )
        if not (path / "trajectories.npz").is_file():
            raise unittest.SkipTest("Set CAFE_EVIDENCE to a passing trial path")
        cls.meta = json.loads((path / "meta.json").read_text())
        with np.load(path / "trajectories.npz", allow_pickle=False) as f:
            cls.data = {
                key: f[key]
                for key in (
                    "watch_xpos",
                    "watch_xquat",
                    "watch_wrench",
                    "contacts",
                    "bean_xpos",
                )
            }

    def check_mutation(self, field, **updates):
        verdict = audit_trial(self.data | updates, self.meta)
        self.assertFalse(verdict["verified"])
        self.assertGreater(verdict[field], 0)

    def test_original(self):
        self.assertTrue(audit_trial(self.data, self.meta)["verified"])

    def test_single_step_spill(self):
        beans = self.data["bean_xpos"].copy()
        beans[1901, 0, 2] += 0.1
        self.check_mutation("spills", bean_xpos=beans)

    def test_single_step_unsupported(self):
        c = self.data["contacts"]
        self.check_mutation("unsupported_steps", contacts=c[c[:, 0] != 1801])

    def test_clutter(self):
        c = self.data["contacts"].copy()
        c[c[:, 9].argmax(), 1:3] = [
            self.meta["geom_names"].index(n) for n in ["cupbase", "lid0"]
        ]
        self.check_mutation("collision_steps", contacts=c)

    def test_external_support(self):
        applied = self.data["watch_wrench"].copy()
        applied[1801, 0, 2] = 1.0
        verdict = audit_trial(self.data | {"watch_wrench": applied}, self.meta)
        self.assertFalse(verdict["verified"])
        self.assertIn("wrench", verdict["error"])

    def test_missing_tray_grip(self):
        c = self.data["contacts"]
        bodies = np.asarray(self.meta["geom_bodyid"])[c[:, 1:3].astype(int)]
        left = np.array([name.startswith("left_") for name in self.meta["body_names"]])
        verdict = audit_trial(
            self.data | {"contacts": c[~left[bodies].any(axis=1)]}, self.meta
        )
        self.assertFalse(verdict["bimanual"])
        self.assertFalse(verdict["verified"])

"""Regression and negative controls for the counterfactual study."""

import copy
import json
import unittest
from pathlib import Path

import numpy as np

from core.audit import score
from scripts.mystery_results import holm, paired
from scripts.mystery_warning import CUTOFF, features
from worlds.mystery.audit import audit_trial
from worlds.mystery.control import Policy
from worlds.mystery.scene import MODES, make, sample

FIX = Path("showcase/mystery")


class Mechanism(unittest.TestCase):
    def test_unprivileged(self):
        # Only the plant changes. Identical proprioceptive signals must produce
        # identical commands, even for radically different payloads.
        light, heavy = make(sample(20)), make(sample(29))
        self.assertNotEqual(light.nq, heavy.nq)
        for m in (light, heavy):
            self.assertEqual(m.neq, 0)
            self.assertAlmostEqual(m.opt.timestep, 1 / 600)
            self.assertEqual(m.geom("cardboard").priority[0], 2)
            np.testing.assert_allclose(m.geom("cardboard").size, [0.052, 0.125, 0.088])
        p = Policy("probe")
        self.assertIsNot(p.m, light)
        self.assertIsNot(p.m, heavy)
        self.assertEqual(p.m.nq, light.nq)
        self.assertEqual(
            tuple(__import__("inspect").signature(p.command).parameters),
            ("qpos", "qvel", "forces", "step"),
        )

    def test_probe_is_time_matched(self):
        policies = [Policy(m) for m in MODES[3:]]
        obs = policies[0].initial
        for step in range(1530, 1668):
            cmds = [
                p.command(obs.qpos[:50], obs.qvel[:49], np.zeros((2, 3)), step)
                for p in policies
            ]
            for cmd in cmds[1:]:
                np.testing.assert_array_equal(cmds[0], cmd)
        for p in policies:
            p.command(obs.qpos[:50], obs.qvel[:49], np.zeros((2, 3)), 1668)
        self.assertNotEqual(policies[0].extra, policies[1].extra)
        self.assertEqual(policies[1].extra, policies[2].extra)

    def test_features_have_no_future(self):
        trace = np.random.default_rng(12).normal(size=(5022, 6))
        before = features(trace)
        trace[CUTOFF:, :] = np.nan
        trace[:, 4:] = np.nan
        np.testing.assert_array_equal(before, features(trace))

    def test_statistics(self):
        flags = np.array([-1, 0, 1, 1])
        t = paired(flags, np.array([[0, 1, 2, 3], [3, 2, 1, 0]]))
        self.assertEqual((t["gains"], t["losses"], t["difference_pp"]), (2, 1, 25))
        t = paired(flags * 0, np.array([[0, 1, 2, 3]]))
        self.assertEqual(t["p"], 1.0)
        tests = [{"p": 0.04}, {"p": 0.01}, {"p": 0.02}]
        holm(tests)
        np.testing.assert_allclose([r["holm_p"] for r in tests], [0.04, 0.03, 0.04])


class Recordings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = FIX / "2003" / "damped"
        with np.load(p / "trajectories.npz") as d:
            cls.data = dict(d)
        cls.meta = json.loads((p / "meta.json").read_text())

    def test_replay(self):
        for s in ("10512", "10521", "2003"):
            for p in sorted((FIX / s).iterdir()):
                if not (p / "meta.json").exists():
                    continue
                r = score(p)
                saved = json.loads((p / "results.json").read_text())
                for k in (
                    "verified",
                    "clean",
                    "unsupported_steps",
                    "rail_ok",
                    "sha256",
                    "first_response_s",
                ):
                    self.assertEqual(r[k], saved[k])
                self.assertAlmostEqual(r["peak_50ms_N"], saved["peak_50ms_N"], places=7)
        self.assertTrue(score(FIX / "2003" / "damped")["clean"])
        self.assertEqual(score(FIX / "2003" / "original")["unsupported_steps"], 6)

    def test_pre_update_window(self):
        p = FIX / "10521" / "dwell"
        r = score(p)
        with np.load(p / "trajectories.npz") as data:
            signals = data["telemetry"]
            before = np.median(signals[1529:1667, :2], axis=0).sum() / 9.81
            after = np.median(signals[1530:1668, :2], axis=0).sum() / 9.81
        self.assertNotAlmostEqual(before, after)
        self.assertAlmostEqual(r["mass_estimate_kg"], before)
        self.assertAlmostEqual(r["post_filter_mass_kg"], after)

    def test_wrong_seed_and_truncated_trace(self):
        meta = copy.deepcopy(self.meta)
        meta["spec"]["mass"] += 0.01
        with self.assertRaises(AssertionError):
            audit_trial(self.data, meta)
        with self.assertRaises(AssertionError):
            audit_trial(
                dict(self.data, telemetry=self.data["telemetry"][:-1]), self.meta
            )

    def test_force_limit_independent_of_placement(self):
        c = self.data["contacts"].copy()
        carton = self.meta["geom_names"].index("cardboard")
        c[(c[:, 1:3] == carton).any(axis=1), 9] *= 3.0
        r = audit_trial(dict(self.data, contacts=c), self.meta)
        self.assertTrue(r["verified"])
        self.assertTrue(r["over_force"])
        self.assertFalse(r["clean"])

    def test_external_help_fails(self):
        w = self.data["watch_wrench"].copy()
        w[1900, 0, 0] = 1.0
        r = audit_trial(dict(self.data, watch_wrench=w), self.meta)
        self.assertFalse(r["unassisted"])
        self.assertFalse(r["clean"])


if __name__ == "__main__":
    unittest.main()

"""Exercise the physical contract and reject corruption in a real warehouse recording."""

import json
import os
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from core.audit import score
from worlds.warehouse.audit import audit_trial
from worlds.warehouse.physics import build_mjcf, sample_seed


class SceneTest(unittest.TestCase):
    def test_physical_model(self):
        xml = ET.fromstring(build_mjcf(sample_seed(1)))
        self.assertIsNone(xml.find("equality"))
        self.assertEqual(
            {j.get("name") for j in xml.iter("freejoint")},
            {"floating_base_joint", "cart_base", "cargo"},
        )
        self.assertTrue(all(float(b.get("gravcomp", 0)) == 0 for b in xml.iter("body")))
        motors = xml.find("actuator")
        self.assertEqual(len(motors), 43)
        self.assertEqual(
            sum(
                "hip" in a.get("joint")
                or "knee" in a.get("joint")
                or "ankle" in a.get("joint")
                for a in motors
            ),
            12,
        )
        for a in motors:
            joint = xml.find(f".//joint[@name='{a.get('joint')}']")
            self.assertEqual(a.get("forcerange"), joint.get("actuatorfrcrange"))
        self.assertEqual(
            sum(
                j.get("name", "").startswith("axle_")
                and float(j.get("frictionloss")) > 0
                for j in xml.iter("joint")
            ),
            4,
        )
        for g in xml.iter("geom"):
            if g.get("class") == "foot_capsule":
                self.assertEqual(float(g.get("friction").split()[0]), 1)


class AuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(
            os.environ.get(
                "WAREHOUSE_TRIAL", "runs/worldbench/warehouse/validation/heuristic"
            )
        )
        if not path.is_dir():
            raise unittest.SkipTest(
                "Set WAREHOUSE_TRIAL to a recorded successful transfer"
            )
        if not score(path)["verified"]:
            raise ValueError(f"{path} does not contain a verified trial")
        cls.meta = json.loads((path / "meta.json").read_text())
        with np.load(path / "trajectories.npz", allow_pickle=False) as a:
            cls.data = dict(a)

    def reject_change(self, key, index, value):
        change = self.data[key].copy()
        change[index] = value
        result = audit_trial({**self.data, key: change}, self.meta)
        self.assertFalse(result["verified"])

    def test_missing_support(self):
        contacts = self.data["contacts"]
        step = len(self.data["watch_xpos"]) // 2
        bodies = np.array(self.meta["geom_bodyid"])[contacts[:, 1:3].astype(int)]
        for name in [
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
        ]:
            with self.subTest(name=name):
                mask = (contacts[:, 0] == step) & (
                    bodies == self.meta["body_names"].index(name)
                ).any(axis=1)
                self.assertTrue(mask.any())
                self.reject_change("contacts", (mask, 9), 0.0)

    def test_geometry_and_actuation(self):
        watch = self.meta["watch"].index
        self.reject_change("watch_xpos", (100, watch("pelvis"), 2), 0.679)
        self.reject_change("watch_xpos", (100, watch("left_ankle_roll_link"), 0), 0.2)
        self.reject_change("watch_xpos", (slice(-300, None), watch("box"), 0), 0.9)
        self.reject_change("watch_xquat", (100, watch("trolley")), [0.0, 1.0, 0.0, 0.0])
        self.reject_change("watch_com", (100, watch("pelvis"), 0), 0.4)
        self.reject_change("watch_wrench", (100, watch("box"), 2), 1.0)
        self.reject_change("actuator_force", (100, 0), 10000.0)
        self.reject_change("qfrc_applied", (100, 2), 1.0)

    def test_assistance(self):
        for change in [{"body_gravcomp": [1.0]}, {"equality_count": 1}]:
            self.assertFalse(
                audit_trial(self.data, {**self.meta, **change})["verified"]
            )

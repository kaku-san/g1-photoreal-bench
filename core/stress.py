"""Seeded Café disturbances. All lengths in metres, masses in kg and times in s."""

import numpy as np


def sample_seed(seed):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    sign = rng.choice((-1.0, 1.0))
    return {
        "start": [0.372 + u(-0.075, 0.075), -0.248 + u(-0.065, 0.065), 0.8001],
        "radius": u(0.032, 0.036),
        "height": u(0.082, 0.091),
        "mass": u(0.12, 0.42),
        "friction": u(0.35, 1.30),
        "speed": sign * u(0.045, 0.105),
        "reverse_time": u(0.43, 0.64),
        "reverse_speed": -sign * u(0.04, 0.095),
        "stop_time": u(0.89, 1.16),
        "impulse_time": u(2.65, 3.14),
        "impulse_ns": rng.choice((-1.0, 1.0)) * u(0.006, 0.023),
        "clutter_count": int(rng.integers(2, 4)),
        "clutter_dx": u(0.115, 0.154),
    }


def velocity(s, t):
    """A velocity servo reverses, then brakes sharply as the gripper approaches."""
    if t < s["reverse_time"]:
        return s["speed"] * min(1, t / 0.15)
    if t < s["stop_time"]:
        return s["reverse_speed"]
    return 0.0

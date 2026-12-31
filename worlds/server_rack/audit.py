"""Independent 600 Hz evidence checks for the rack task."""

import numpy as np

from .geometry import CABLE_COUNT

WATCH = ["plug", "port", "rack", "pcb", "latch_-1", "latch_1"] + [
    f"cable_{i:02}" for i in range(CABLE_COUNT)
]


def audit_trial(a, meta):
    w = meta["watch"]
    i = w.index("plug")
    port = w.index("port")
    p = a["watch_xpos"]
    delta = 1000 * (p[:, i] - p[:, port])
    depth = delta[:, 0]
    n = len(depth)
    quat = a["watch_xquat"][:, i]
    # Absolute quaternion dot with identity measures the full rotation, including roll.
    angle = np.degrees(2 * np.arccos(np.clip(np.abs(quat[:, 0]), 0, 1)))

    c = a["contacts"]
    t = c[:, 0].astype(int)
    geoms = c[:, 1:3].astype(int)
    geom_names = np.asarray(meta["geom_names"])[geoms]
    bodies = np.asarray(meta["body_names"])[np.asarray(meta["geom_bodyid"])[geoms]]
    target = (bodies == "plug").any(1)
    robot = np.isin(
        bodies, meta["body_names"][1 : meta["body_names"].index("rack")]
    ).any(1)
    latch = np.isin(bodies, ["latch_-1", "latch_1"]).any(1)
    port_contact = latch | (bodies == "port").any(1)
    shelf = np.char.startswith(geom_names, "service_").any(1)
    blocked = (
        (bodies == "pcb").any(1)
        | np.char.startswith(geom_names, "rail_").any(1)
        | np.char.startswith(geom_names, "blade_").any(1)
        | np.char.startswith(geom_names, "harness_").any(1)
    )

    def total(mask, values):
        return np.bincount(t[mask], weights=values[mask], minlength=n)

    def present(mask):
        return np.bincount(t[mask], minlength=n) > 0

    # Sum the norms across each interface, so opposing forces never cancel.
    force = np.hypot(c[:, 9], c[:, 10])
    finger = total(target & robot, force)
    seat = total(target & port_contact, force)
    left = np.char.startswith(bodies, "left_hand_").any(1)
    right = np.char.startswith(bodies, "right_hand_").any(1)
    cable = np.char.startswith(bodies, "cable_").any(1)
    guide = total(cable & left, force)
    pushing = total(target & right, force)
    overlap = np.count_nonzero((guide > 0.001) & (pushing > 0.001))
    peak = max(np.max(finger), np.max(seat))
    supported = present(target & (port_contact | shelf) & (c[:, 9] > 0))
    held = present(robot)
    # MuJoCo's contact normal points from geom 1 to geom 2. Resolve the normal
    # load on the plug into +X independently of the prescribed pull wrench.
    nx = np.where(bodies[:, 0] == "plug", -c[:, 6], c[:, 6])
    latch_reaction = total(target & latch, nx * c[:, 9])

    wrench = a["watch_wrench"]
    pull = np.isclose(wrench[:, i, 0], -2.0)
    ticks = np.flatnonzero(pull)
    expected = np.zeros_like(wrench)
    expected[pull, i, 0] = -2
    start = ticks[0] if len(ticks) else n - 1
    contiguous = (
        len(ticks) == 300
        and np.all(np.diff(ticks) == 1)
        and start >= 30
        and ticks[-1] < n - 30
    )
    reaction = np.mean(latch_reaction[pull]) if len(ticks) else 0.0
    # Require 50 ms of hand clearance before pull and include the settling tail.
    after = slice(max(start - 30, 0), None)
    errors = []
    if depth[0] > -40 or np.max(finger) < 0.5:
        errors.append("no_insertion")
    if meta["mode"] == "bimanual" and (overlap < 30 or guide.max() > 5):
        errors.append("cable_guide")
    if not contiguous or not np.allclose(wrench, expected):
        errors.append("pull")
    if np.any(a["qfrc_applied"]):
        errors.append("external_force")
    if np.any(held[after]):
        errors.append("hand_support")
    if np.any(depth[after] < 14) or np.any(depth > 20.5):
        errors.append("depth")
    if np.any(angle[after] > 4):
        errors.append("angle")
    if np.max(np.abs(delta[after, 1:])) > 1.8:
        errors.append("alignment")
    if reaction < 0.5:
        errors.append("no_latch_load")
    if peak > 35:
        errors.append("force")
    if np.any(blocked):
        errors.append("collision")
    if not np.all(supported):
        errors.append("unsupported")
    return {
        "verified": not errors,
        "errors": errors,
        "depth_mm": depth[-1],
        "angle_deg": angle[-1],
        "min_retention_mm": depth[after].min(),
        "pull_steps": len(ticks),
        "peak_retention_deg": angle[after].max(),
        "mean_latch_reaction_n": reaction,
        "pull_impulse_ns": -wrench[:, i, 0].sum() / 600,
        "peak_force_n": peak,
        "peak_hand_n": finger.max(),
        "peak_socket_n": seat.max(),
        "bimanual_steps": int(overlap),
        "peak_guide_n": guide.max(),
        "collision_steps": int(present(blocked).sum()),
        "unsupported_steps": int((~supported).sum()),
    }

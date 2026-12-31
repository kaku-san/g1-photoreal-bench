"""Independent, 600 Hz contact and stability audit of the warehouse task."""

import numpy as np
from scipy.spatial.transform import Rotation


def audit_trial(a, meta):
    watch = meta["watch"].index
    geoms = meta["geom_names"].index
    body = np.array(meta["geom_bodyid"])
    names = meta["body_names"]
    xyz = a["watch_xpos"]
    quat = a["watch_xquat"]
    n = len(xyz)
    contacts = a["contacts"]
    pair = contacts[:, 1:3].astype(int)
    step = contacts[:, 0].astype(int)
    force = contacts[:, 9]
    box = watch("box")
    carton = geoms("cardboard")
    last = slice(-meta["hz"] // 2, None)

    def rot(i):
        return Rotation.from_quat(quat[:, i], scalar_first=True).as_matrix()

    def tilt(i):
        return np.rad2deg(np.arccos(np.clip(rot(i)[:, 2, 2], -1, 1)))

    def load(mask):
        return np.bincount(step[mask], weights=force[mask], minlength=n)

    # Orient normals toward the carton, independent of MuJoCo's pair ordering.
    mask = (pair == carton).any(axis=1)
    other = np.where(pair[:, 0] == carton, pair[:, 1], pair[:, 0])
    normal = contacts[:, 6:9] * np.where(pair[:, 0] == carton, -1, 1)[:, None]
    lateral = rot(box)[:, :, 1]
    inward = np.sum(normal * lateral[step], axis=1)
    y = np.sum((contacts[:, 3:6] - xyz[step, box]) * lateral[step], axis=1)
    sizes = np.asarray(meta["geom_size"])
    half = sizes[carton]
    deck = load(mask & (other == geoms("deck")) & (normal[:, 2] > 0.9))
    bay = load(mask & (other == geoms("bay")) & (normal[:, 2] > 0.9))
    hands = []
    touching = np.zeros(n)
    feet = []
    foot_load = []
    for side, sign in (("left", 1), ("right", -1)):
        hand = [
            i
            for i, name in enumerate(names)
            if name.startswith(side + "_hand_") or name == side + "_wrist_yaw_link"
        ]
        hit = mask & np.isin(body[other], hand)
        touching += load(hit)
        hands.append(load(hit & (inward * sign < -0.9) & (y * sign > half[1] - 0.003)))
        foot = side + "_ankle_roll_link"
        feet.append(xyz[:, watch(foot)])
        sole = (body[pair] == names.index(foot)).any(axis=1)
        foot_load.append(load(sole & (pair == geoms("floor")).any(axis=1)))
    loss = (deck + bay < 0.1) & ((hands[0] < 0.1) | (hands[1] < 0.1))
    raised = xyz[:, box, 2] - xyz[0, box, 2] > 0.10
    both = (hands[0] > 1) & (hands[1] > 1)
    opposed = raised & both & (deck + bay < 0.1)
    start = np.all(deck[:60] > 1) and np.any(both & (deck > 1))
    landed = (
        np.any(both & (bay > 1)) and np.all(bay[last] > 1) and not touching[last].any()
    )
    # Compute exact extents of the rotated carton in the shelf frame.
    rack = watch("shelf")
    shelf_R = rot(rack)[last].transpose(0, 2, 1)
    local = np.einsum("tij,tj->ti", shelf_R, (xyz[:, box] - xyz[:, rack])[last])
    extent = np.abs(shelf_R @ rot(box)[last]) @ half
    margin = (sizes[geoms("bay"), :2] - np.abs(local[:, :2]) - extent[:, :2]).min()
    still = np.max(np.ptp(local, axis=0)) < 0.002
    landed = landed and still and margin > 0 and tilt(box)[last].max() < 3
    level = tilt(watch("trolley")).max()
    pelvis = watch("pelvis")
    hip = xyz[:, pelvis, 2].min()
    slip = max(np.linalg.norm(f[:, :2] - f[0, :2], axis=1).max() for f in feet)
    missing = np.any(np.array(foot_load) < 1, axis=0)
    # Conservative interior rectangle of G1 support polygon, excluding toes and heels.
    left, right = feet
    com = a["watch_com"][:, pelvis, :2]
    # Include the entire payload during the unsupported-by-fixtures interval.
    mass = meta["body_mass"][names.index("box")]
    robot = sum(meta["body_mass"][names.index("pelvis") : names.index("trolley")])
    com = np.where(
        (deck + bay < 0.1)[:, None],
        (com * robot + a["watch_com"][:, box, :2] * mass) / (robot + mass),
        com,
    )
    com_margin = np.minimum.reduce(
        [
            com[:, 0] - np.maximum(left[:, 0], right[:, 0]) + 0.044,
            np.minimum(left[:, 0], right[:, 0]) + 0.123 - com[:, 0],
            left[:, 1] - com[:, 1],
            com[:, 1] - right[:, 1],
        ]
    )
    standing = (
        hip > 0.68
        and tilt(pelvis).max() < 15
        and slip < 0.015
        and not missing.any()
        and com_margin.min() > 0
    )
    free = [
        meta["joint_type"][meta["joint_names"].index(j)] == 0
        for j in ("floating_base_joint", "cart_base", "cargo")
    ]
    unassisted = (
        all(free)
        and not any(meta["body_gravcomp"])
        and not meta["equality_count"]
        and not np.any(a["watch_wrench"])
        and not np.any(a["qfrc_applied"])
    )
    torque_ok = True
    if "torque_limits" in meta:
        lower, upper = np.asarray(meta["torque_limits"]).T
        torques = a["actuator_force"]
        torque_ok = np.all((torques >= lower - 1e-6) & (torques <= upper + 1e-6))
    verified = (
        torque_ok
        and standing
        and level < 8
        and unassisted
        and start
        and opposed.sum() >= 300
        and not loss.any()
        and landed
    )
    return {
        "verified": bool(verified),
        "unassisted": bool(unassisted),
        "standing": bool(standing),
        "peak_joint_speed_rad_s": np.max(np.abs(a["qvel"][:, 6:49])),
        "min_pelvis_m": hip,
        "max_foot_slip_mm": slip * 1000,
        "min_foot_load_N": np.min(foot_load),
        "unsupported_foot_steps": missing.sum(),
        "min_com_margin_mm": com_margin.min() * 1000,
        "max_trolley_tilt_deg": level,
        "mass_kg": meta["body_mass"][names.index("box")],
        "max_box_tilt_deg": tilt(box).max(),
        "lift_mm": (xyz[:, box, 2].max() - xyz[0, box, 2]) * 1000,
        "opposing_lift_steps": opposed.sum(),
        "unsupported_steps": loss.sum(),
        "shelf_overlap_steps": (both & (bay > 1)).sum(),
        "peak_shelf_load_N": bay.max(),
        "final_margin_mm": margin * 1000,
        "start_on_trolley": bool(start),
        "released_on_shelf": bool(landed),
    }

"""Offline Café verdict. Phase strings and controller predictions are irrelevant."""

import numpy as np
from scipy.spatial.transform import Rotation


def audit_trial(a, meta):
    names, watch = meta["body_names"], meta["watch"]
    s = meta["stress"]
    assert not any(meta["body_gravcomp"])
    x = a["watch_xpos"]
    n = len(x)
    hz = meta["hz"]
    tail = slice(-hz // 2, None)
    item = watch.index("item")
    tray = watch.index("tray")
    p, d = x[:, item], x[:, tray]
    Q = a["watch_xquat"]
    R = Rotation.from_quat(Q[:, item], scalar_first=True).as_matrix()
    S = Rotation.from_quat(Q[:, tray], scalar_first=True).as_matrix()
    tilt = np.degrees(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
    beans = [names.index(f"drop{k}_{j}") for k in range(4) for j in range(7)]
    assert np.isclose(
        sum(meta["body_mass"][i] for i in beans + [names.index("item")]), s["mass"]
    )
    if "bean_xpos" not in a:
        return {"verified": False, "error": "Missing 600 Hz bean evidence"}
    centers = a["bean_xpos"]
    assert centers.shape == (n, 28, 3) and np.isfinite(centers).all()
    # The only prescribed wrench on a watched body is the declared lateral
    # disturbance. Reject any extra forces, including vertical support.
    wrenches = a["watch_wrench"]
    expected = np.zeros_like(wrenches)
    pulse = round(s["impulse_time"] * hz)
    expected[pulse : pulse + 12, item, 0] = s["impulse_ns"] * hz / 12
    if not np.allclose(wrenches, expected, rtol=1e-6, atol=1e-8):
        return {"verified": False, "error": "Unexpected external wrench"}
    local = np.einsum("fij,fjk->fik", centers - p[:, None], R)
    outside = (
        (np.linalg.norm(local[:, :, :2], axis=2) > s["radius"])
        | (local[:, :, 2] < 0)
        | (local[:, :, 2] > s["height"])
    )
    spills = int(outside.any(axis=0).sum())

    c = a["contacts"]
    i, j = np.asarray(meta["geom_bodyid"])[c[:, 1:3].astype(int)].T

    def load(first, second):
        u = np.array([name.startswith(first) for name in names])
        v = np.array([name.startswith(second) for name in names])
        valid = (u[i] & v[j]) | (u[j] & v[i])
        return (
            np.bincount(c[valid, 0].astype(int), weights=c[valid, 9], minlength=n)
            > 0.001
        )

    def pinch(obj, side):
        touch = load(obj, (side + "_hand_", side + "_wrist_yaw_link"))
        opposed = load(obj, side + "_hand_thumb") & load(
            obj, (side + "_hand_middle", side + "_hand_index")
        )
        return touch, opposed

    hand, grip = pinch("item", "right")
    left, stabilize = pinch("tray", "left")
    landed = load("item", "tray")
    on_counter = load("item", "source")
    collision = load(
        "clutter", ("left_", "right_", "torso", "pelvis", "item", "drop", "tray")
    )
    lifted = p[:, 2] > 0.825
    in_flight = np.maximum.accumulate(lifted) & ~landed & ~on_counter
    unsupported = int(np.count_nonzero(in_flight & ~hand))
    carried = int(np.count_nonzero(grip & lifted)) >= hz // 2
    seated = np.maximum.accumulate(lifted) & landed
    # Fingers can chatter while opening. Release means 50 ms continuously
    # loaded on the tray without the hand. Never debounce unsupported frames.
    quiet = np.convolve((seated & ~hand).astype(int), np.ones(30, dtype=int))[:n]
    released = np.maximum.accumulate(quiet == 30)
    retouch = bool(np.any(released & hand))
    overlap = int(np.count_nonzero(hand & seated))
    final = np.einsum("fi,fij->fj", p - d, S)
    stable = bool(
        landed[tail].all()
        and not hand[tail].any()
        and np.max(tilt[tail]) < 10
        and np.max(np.abs(final[tail, :2])) < 0.045
        and np.max(np.abs(final[tail, 2] - 0.011)) < 0.004
        and np.max(np.ptp(p[tail], axis=0)) < 0.006
    )
    tray_error = np.linalg.norm(d[:, :2] - [0.372, -0.026], axis=1)
    slide = d[0, 1] - d[-1, 1]
    tray_placed = bool(
        slide > 0.03
        and np.max(tray_error[tail]) < 0.035
        and np.max(np.abs(d[tail, 2] - 0.8)) < 0.005
        and np.min(S[tail, 2, 2]) > 0.99
    )
    bimanual = bool(
        (stabilize & lifted).sum() >= hz // 2
        and (left & hand & seated).any()
        and left[tail].mean() > 0.95
        and (stabilize & (d[:, 1] > -0.015)).any()
    )
    passed = bool(
        n >= 5 * hz
        and carried
        and not unsupported
        and stable
        and not retouch
        and overlap
        and tray_placed
        and bimanual
        and not spills
        and not collision.any()
        and p[:, 2].min() > 0.765
        and tilt.max() < 45
    )
    return {
        "verified": passed,
        "spills": spills,
        "unsupported_steps": unsupported,
        "collision_steps": int(collision.sum()),
        "opposing_lift": carried,
        "overlap_steps": overlap,
        "retouch": retouch,
        "final_stable": stable,
        "tray_placed": tray_placed,
        "bimanual": bimanual,
        "peak_lift_mm": float((p[:, 2].max() - 0.8) * 1000),
        "peak_tilt_deg": float(tilt.max()),
        "tray_slide_mm": float(slide * 1000),
        "tray_error_mm": float(1000 * tray_error[-1]),
        "seat_error_mm": float(1000 * np.linalg.norm(final[-1, :2])),
    }

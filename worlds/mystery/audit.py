"""Score every integration step with the original warehouse contact contract."""

import hashlib

import numpy as np

from worlds.warehouse.audit import audit_trial as warehouse_score

from .scene import sample


def audit_trial(a, meta):
    spec = meta["spec"]
    # Seed regeneration can differ by a few final bits between x86 and ARM.
    # Compare input metadata only. All scoring thresholds and recorded signals
    # retain full precision, and core.audit checks the original file digests.
    reference = sample(meta["seed"])
    assert spec.keys() == reference.keys()
    for key, val in reference.items():
        if isinstance(val, (float, list)):
            assert np.shape(spec[key]) == np.shape(val)
            assert np.allclose(spec[key], val, rtol=0, atol=1e-14), key
        else:
            assert spec[key] == val, key
    assert len(a["watch_xpos"]) == 5022
    names = meta["body_names"]
    ids = meta["watch"]
    # The inherited CoM calculation expects the total carton mass on the box.
    # Combine shell and any child mass, using MuJoCo's recorded subtree COM.
    masses = np.array(meta["body_mass"])
    box = names.index("box")
    if spec["fraction"]:
        masses[box] += masses[names.index("ballast")]
    assert abs(masses[box] - spec["mass"]) < 1e-8
    out = warehouse_score(a, dict(meta, body_mass=masses.tolist()))
    contacts = a["contacts"]
    i, j = contacts[:, 1:3].astype(int).T
    carton = meta["geom_names"].index("cardboard")
    other = np.where(i == carton, j, i)
    is_box = (i == carton) | (j == carton)
    wrist = []
    for s in ("left", "right"):
        hit = (
            np.isin(
                np.array(meta["geom_bodyid"])[other],
                [
                    k
                    for k, n in enumerate(names)
                    if n.startswith(s + "_hand_") or n == s + "_wrist_yaw_link"
                ],
            )
            & is_box
        )
        f = np.bincount(
            contacts[hit, 0].astype(int), weights=contacts[hit, 9], minlength=5022
        )
        wrist.append(np.convolve(f, np.ones(30) / 30, mode="valid").max())
    peak = max(wrist)
    assert np.isfinite(peak)
    q = a["watch_xquat"][:, ids.index("box")]
    tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))
    cart = a["watch_xpos"][:, ids.index("box")]
    slide = a["rail_m"]
    assert np.isfinite(slide).all() and len(slide) == 5022
    rail_ok = bool(np.max(abs(slide)) < 0.094)
    if not spec["fraction"]:
        assert not slide.any()
    trace = a["telemetry"]
    assert trace.shape == (5022, 6) and np.isfinite(trace).all()
    applies = meta["mode"] in ("dwell", "probe", "recover")
    # The policy reads the previous tick before updating the filter. Retain
    # the old post-update diagnostic separately for the archived scorecards.
    estimated = imbalance = request = post = None
    if applies:
        post = float(np.median(trace[1530:1668, :2], axis=0).sum() / 9.81)
        v = np.median(trace[1529:1667, :2], axis=0)
        estimated = float(v.sum() / 9.81)
        imbalance = float((v[0] - v[1]) / max(1.0, v.sum()))
        if meta["mode"] != "dwell":
            request = float(np.clip(5 * (estimated - 2.2) + 4 * abs(imbalance), -3, 6))
            assert abs(request - trace[1668, 4]) < 1e-12
    alarm = np.flatnonzero(trace[:, 5] > 0)
    excess = peak > spec["force_limit"]
    # Distinguish transient tilt recovery from a strict, continuous-support pass.
    risk = np.flatnonzero(tilt > 5.0)
    assert len(a["work_J"]) == 5022 and np.isfinite(a["work_J"]).all()
    # Fingerprint all 600 Hz payload poses before acting on an estimate.
    prefix = hashlib.sha256(cart[:1668].tobytes() + trace[:1668].tobytes()).hexdigest()
    out.update(
        pre_estimate_sha256=prefix,
        kind=spec["kind"],
        force_limit_N=spec["force_limit"],
        peak_50ms_N=float(peak),
        over_force=bool(excess),
        load_travel_mm=float(np.ptp(slide) * 1000),
        mass_estimate_kg=estimated,
        post_filter_mass_kg=post,
        estimated_imbalance=imbalance,
        probe_request_N=request,
        mass_error_kg=abs(estimated - spec["mass"]) if applies else None,
        probe_height_mm=float((cart[1668, 2] - cart[0, 2]) * 1000) if applies else None,
        first_response_s=float(alarm[0] / 600) if len(alarm) else None,
        tilt_event=bool(len(risk)),
        tilt_recovered=bool(
            len(risk)
            and out["released_on_shelf"]
            and out["standing"]
            and tilt[-300:].max() < 3
        ),
        rail_ok=rail_ok,
        clean=bool(out["verified"] and not excess and rail_ok),
        effort_J=float(np.sum(a["work_J"])),
        duration_s=8.37,
    )
    return out

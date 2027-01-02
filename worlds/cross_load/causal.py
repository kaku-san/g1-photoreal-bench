"""Causal contact-physics study for the 0/40 bounded-rail sliding-load barrier.

Holds the frozen v2 controller (worlds/cross_load/residual_v2.py, 100,656 bytes)
100% byte-identical and tests two causal questions across all four humanoids
(booster_k1, unitree_g1, booster_t1, unitree_h1_2):

1. Controlled static-hold impulse ceiling (v_crit): what internal end-stop impact
   velocity causally triggers a 5 ms zero-normal-force palm gap even on a
   stationary robot squeezing at steady preload?
2. Matched 40-start sliding panel (seeds 600-609 x 4 robots): how do outer palm
   compliance, realistic internal cardboard sliding friction (mu_in = 0.30 with
   hard +/-70 mm end-stops), and compliant cardboard/foam end-stops (solref =
   0.035 s) change strict zero-gap passes for the exact same frozen controller?
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "results/cross_load/causal"
ROBOTS = ("booster_k1", "unitree_g1", "booster_t1", "unitree_h1_2")
CONDITIONS = ("hard_ice", "soft_palms", "cardboard_friction", "foam_bumper")
V_GRID = (20, 40, 60, 80, 100, 120, 140, 180, 220, 300, 450, 600)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_worker(robot: str, seeds: list[int]):
    import mujoco as mj
    import numpy as np

    from .audit import Audit, identity
    from .scene import ROBOT, T, UP, cb, plant, sensors, setup, trial
    from .residual_v2 import ResidualV2
    from .seal_v2 import verify
    from .stop import EndStop

    assert ROBOT == robot
    verify()
    base = setup()
    kg = round(float(base[0].body_mass.sum()), 6)
    ctrl_id = identity(UP / "controller", Path(__file__).with_name("residual_v2.py"))

    # Part 1: Controlled static-hold impulse ceiling (v_crit) under solref = 0.010, 0.025, 0.040
    vcrit_rows = []
    for sr in (0.010, 0.025, 0.040):
        vcrit = None
        f_pre_ref = 0.0
        f_min_at_vcrit = 0.0
        for v_mm in V_GRID:
            sim, d, mu, mass = trial(base, 600, "sliding_load")
            sim.geom_solref[sim.geom("cardboard").id] = [sr, 1.0]
            ctrl = cb.Controller(base[0])
            pol = ResidualV2(ctrl)
            pol.ref = base[2].qpos[0, 7:]
            n = base[0].nq
            for _ in range(45):
                d.ctrl[:] = pol.servo(
                    d.qpos[7:n],
                    d.qvel[6 : n - 1],
                    d.qpos[3:7],
                    d.qvel[3:6],
                    d.actuator_force,
                    d.ctrl.copy(),
                    0.0,
                )
                mj.mj_step(sim, d)
            d.qpos[-1] = 0.0698
            d.qvel[-1] = v_mm / 1000.0
            stop = EndStop()
            aud = Audit(sim, ctrl.robot, True)
            for _ in range(6):
                d.ctrl[:] = pol.servo(
                    d.qpos[7:n],
                    d.qvel[6 : n - 1],
                    d.qpos[3:7],
                    d.qvel[3:6],
                    d.actuator_force,
                    d.ctrl.copy(),
                    0.0,
                )
                stop.mj_step(sim, d)
                aud.tick(sim, d)
            _, tr = aud.finish(True)
            f_pre = float(tr["normals"][0, 2:].min())
            f_min = float(tr["normals"][:, 2:].min())
            if v_mm == V_GRID[0]:
                f_pre_ref = f_pre
            if f_min <= 0.1 and vcrit is None:
                vcrit = v_mm
                f_min_at_vcrit = f_min
                break
        vcrit_rows.append(
            {
                "robot": robot,
                "kg": kg,
                "solref_s": sr,
                "preload_min_N": round(f_pre_ref, 2),
                "v_crit_mm_s": vcrit if vcrit is not None else f">{V_GRID[-1]}",
                "f_min_at_vcrit_N": round(f_min_at_vcrit, 3),
                **ctrl_id,
            }
        )

    # Part 2: Matched 40-start sliding panel (seeds 600-609) across 4 contact conditions
    panel_rows = []
    for seed in seeds:
        for cond in CONDITIONS:
            sim, d, mu, mass = trial(base, seed, "sliding_load")
            stop = EndStop()
            if cond == "soft_palms":
                sim.geom_solref[sim.geom("cardboard").id] = [0.025, 1.0]
            elif cond == "cardboard_friction":
                jid = sim.joint("rail").id
                sim.dof_frictionloss[sim.jnt_dofadr[jid]] = (
                    0.30 * (0.55 * mass) * 9.81
                )
            elif cond == "foam_bumper":
                jid = sim.joint("rail").id
                sim.jnt_solref[jid] = [0.035, 1.0]
                sim.jnt_solimp[jid] = [0.9, 0.95, 0.005, 0.5, 2.0]
                stop = None

            lateral = 0.0
            R = np.empty(9)
            ctrl = cb.Controller(base[0])
            n = base[0].nq
            measured = SimpleNamespace(qpos=d.qpos[:n], qvel=d.qvel[: n - 1])
            stream = sensors.Stream(
                base[0], np.random.default_rng(seed + 1000), base[2].qpos[0, 3:7]
            )
            stream.sample(measured)
            aud = Audit(sim, ctrl.robot, True)
            ctrl.reset(None, base[2].window(0, 51))
            issued = []
            poses = 0
            pol = ResidualV2(ctrl)
            peak_rail_mm = 0.0
            for k in range(len(base[2]) - 1):
                obs = stream.packet(k, np.array(issued).reshape(-1, sim.nu))
                target, _ = pol.act(obs, base[2].window(k, k + 51))
                target = plant.full(target)
                issued.append(target.copy())
                d.ctrl[:] = target
                for _ in range(4):
                    d.ctrl[:] = pol.servo(
                        d.qpos[7:n],
                        d.qvel[6 : n - 1],
                        d.qpos[3:7],
                        d.qvel[3:6],
                        d.actuator_force,
                        target,
                        lateral,
                    )
                    if poses % 4 == 0:
                        issued[-1] = d.ctrl.copy()
                    poses += 1
                    plant.limit_speed(sim, measured)
                    mj.mju_quat2Mat(R, d.qpos[3:7])
                    if stop is not None:
                        stop.mj_step(sim, d)
                    else:
                        mj.mj_step(sim, d)
                    peak_rail_mm = max(peak_rail_mm, abs(float(d.qpos[-1])) * 1000.0)
                    lateral = float(
                        (d.qacc[:3] - sim.opt.gravity) @ R.reshape(3, 3)[:, 1]
                    )
                    if (
                        d.warning.number.any()
                        or d.xfrc_applied.any()
                        or d.qfrc_applied.any()
                    ):
                        raise RuntimeError("solver or external forces")
                    stream.sample(measured)
                    aud.tick(sim, d)
                if d.qpos[2] < 0.45 * base[2].qpos[0, 2]:
                    break
            res, _ = aud.finish(poses == round(T * 200))
            panel_rows.append(
                {
                    "robot": robot,
                    "kg": kg,
                    "seed": seed,
                    "condition": cond,
                    "controller": "v2",
                    "payload_kg": round(float(mass), 6),
                    "mu": round(float(mu), 6),
                    "pass_strict": res["pass_strict"],
                    "motion": res["motion"],
                    "standing": res["standing"],
                    "drop": res["drop"],
                    "other_contact": res["other_contact"],
                    "max_gap_ms": res["max_gap_ms"],
                    "gap_ms": res["gap_ms"],
                    "first_gap_ms": res["first_gap_ms"],
                    "peak_tilt_deg": round(float(res["peak_tilt_deg"]), 3),
                    "peak_normal_N": round(float(res["peak_normal_N"]), 2),
                    "impacts": stop.impacts if stop is not None else 0,
                    "peak_rail_mm": round(peak_rail_mm, 3),
                    **ctrl_id,
                }
            )
            print(
                f"  {robot:12s} s{seed} {cond:18s}: pass={int(res['pass_strict'])} "
                f"gap={res['max_gap_ms']:4d}ms drop={int(res['drop'])} rail={peak_rail_mm:5.1f}mm",
                flush=True,
            )

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"worker_{robot}.json").write_text(
        json.dumps({"vcrit": vcrit_rows, "panel": panel_rows}, indent=2)
    )


def render_chart(summary: dict, svg_path: Path):
    labels = [
        ("hard_ice", "Instantaneous wall · 0 rail friction (v2 baseline)", "#6e8794"),
        ("soft_palms", "Softer palm elastomer (solref 25 ms) · 0 friction", "#ffbf55"),
        ("foam_bumper", "Compliant cardboard end-stop (35 ms) · 0 friction", "#5ad4ff"),
        ("cardboard_friction", "Dry cardboard friction (mu=0.30) · hard wall", "#77f7cf"),
    ]
    W, H = 960, 420
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#091822"/>',
        '<text x="48" y="44" fill="#77f7cf" font-family="SFMono-Regular,Consolas,monospace" font-size="13" font-weight="600" letter-spacing="1.2">G1-WORLDBENCH  /  CAUSAL CONTACT-MODEL STUDY  /  FROZEN V2 (100,656 B)</text>',
        '<text x="48" y="88" fill="#ffffff" font-family="Helvetica Neue,Helvetica,Arial,sans-serif" font-size="31" font-weight="600">Same controller. Different contact physics.</text>',
        '<text x="48" y="116" fill="#b2c4ce" font-family="Helvetica Neue,Helvetica,Arial,sans-serif" font-size="15">40 matched sliding-load starts (seeds 600–609 × 4 humanoids, including unseen Booster T1). Zero controller changes.</text>',
        '<line x1="48" y1="138" x2="912" y2="138" stroke="#ffffff26"/>',
        '<text x="48" y="162" fill="#8ea4b0" font-family="SFMono-Regular,Consolas,monospace" font-size="12" font-weight="600">CONTACT MODEL</text>',
        '<text x="530" y="162" fill="#8ea4b0" font-family="SFMono-Regular,Consolas,monospace" font-size="12" font-weight="600">STRICT PASSES / 40</text>',
        '<text x="795" y="162" fill="#8ea4b0" font-family="SFMono-Regular,Consolas,monospace" font-size="12" font-weight="600" text-anchor="end">NO DROP</text>',
        '<text x="905" y="162" fill="#8ea4b0" font-family="SFMono-Regular,Consolas,monospace" font-size="12" font-weight="600" text-anchor="end">UNSEEN T1</text>',
    ]
    y = 200
    for key, title, color in labels:
        st = summary["by_condition"][key]
        strict = st["strict"]
        nodrop = st["no_drop"]
        t1 = st["booster_t1_strict"]
        bar_w = max(2, round(190 * strict / 40.0))
        lines.append(
            f'<text x="48" y="{y}" fill="#ffffff" font-family="Helvetica Neue,Helvetica,Arial,sans-serif" font-size="16" font-weight="500">{title}</text>'
        )
        lines.append(
            f'<rect x="530" y="{y - 13}" width="190" height="14" rx="2" fill="#172d3a"/>'
        )
        lines.append(
            f'<rect x="530" y="{y - 13}" width="{bar_w}" height="14" rx="2" fill="{color}"/>'
        )
        lines.append(
            f'<text x="734" y="{y}" fill="{color}" font-family="SFMono-Regular,Consolas,monospace" font-size="16" font-weight="700">{strict}</text>'
        )
        lines.append(
            f'<text x="795" y="{y}" fill="#dce6e3" font-family="SFMono-Regular,Consolas,monospace" font-size="15" text-anchor="end">{nodrop}/40</text>'
        )
        lines.append(
            f'<text x="905" y="{y}" fill="#dce6e3" font-family="SFMono-Regular,Consolas,monospace" font-size="15" text-anchor="end">{t1}/10</text>'
        )
        y += 46
    lines.append('<line x1="48" y1="376" x2="912" y2="376" stroke="#ffffff26"/>')
    vc = summary["vcrit_solref_010"]
    vc_str = " · ".join(f"{r}: {vc[r]} mm/s" for r in ROBOTS)
    lines.append(
        f'<text x="48" y="400" fill="#8ea4b0" font-family="SFMono-Regular,Consolas,monospace" font-size="12">Static-hold impulse ceiling (solref 10 ms): {vc_str}</text>'
    )
    lines.append("</svg>")
    svg_path.write_text("\n".join(lines))


def compile_results():
    vcrit_rows = []
    panel_rows = []
    for robot in ROBOTS:
        wf = OUT / f"worker_{robot}.json"
        data = json.loads(wf.read_text())
        vcrit_rows.extend(data["vcrit"])
        panel_rows.extend(data["panel"])

    vcrit_csv = OUT / "vcrit.csv"
    with vcrit_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(vcrit_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(vcrit_rows)

    panel_csv = OUT / "panel_600.csv"
    with panel_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(panel_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(panel_rows)

    by_cond = {}
    for cond in CONDITIONS:
        rows = [r for r in panel_rows if r["condition"] == cond]
        t1 = [r for r in rows if r["robot"] == "booster_t1"]
        by_cond[cond] = {
            "trials": len(rows),
            "strict": sum(bool(r["pass_strict"]) for r in rows),
            "no_drop": sum(not bool(r["drop"]) for r in rows),
            "standing": sum(bool(r["standing"]) for r in rows),
            "booster_t1_strict": sum(bool(r["pass_strict"]) for r in t1),
            "booster_t1_no_drop": sum(not bool(r["drop"]) for r in t1),
            "by_robot": {
                rob: {
                    "strict": sum(
                        bool(r["pass_strict"]) for r in rows if r["robot"] == rob
                    ),
                    "no_drop": sum(
                        not bool(r["drop"]) for r in rows if r["robot"] == rob
                    ),
                }
                for rob in ROBOTS
            },
        }

    vcrit_010 = {
        r["robot"]: r["v_crit_mm_s"] for r in vcrit_rows if r["solref_s"] == 0.010
    }
    vcrit_025 = {
        r["robot"]: r["v_crit_mm_s"] for r in vcrit_rows if r["solref_s"] == 0.025
    }
    vcrit_040 = {
        r["robot"]: r["v_crit_mm_s"] for r in vcrit_rows if r["solref_s"] == 0.040
    }

    summary = {
        "controller": "v2",
        "source_bytes": panel_rows[0]["source_bytes"],
        "source_sha256": panel_rows[0]["source_sha256"],
        "seeds": list(range(600, 610)),
        "robots": list(ROBOTS),
        "vcrit_solref_010": vcrit_010,
        "vcrit_solref_025": vcrit_025,
        "vcrit_solref_040": vcrit_040,
        "by_condition": by_cond,
        "sha256": {
            "vcrit.csv": sha(vcrit_csv),
            "panel_600.csv": sha(panel_csv),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    render_chart(summary, BASE / "gallery/cross-load-causal.svg")

    # Remove per-robot scratch JSONs so results/cross_load/causal stays spotless
    for robot in ROBOTS:
        (OUT / f"worker_{robot}.json").unlink(missing_ok=True)

    # Print executive summary
    print("\n=== CAUSAL STUDY SUMMARY (Frozen v2, 100,656 B) ===")
    print("Static-hold v_crit (mm/s):")
    for rob in ROBOTS:
        print(
            f"  {rob:12s}: solref=10ms -> {str(vcrit_010[rob]):>5s} | "
            f"25ms -> {str(vcrit_025[rob]):>5s} | 40ms -> {str(vcrit_040[rob]):>5s}"
        )
    print("\nMatched 40-start sliding panel (seeds 600-609):")
    for cond in CONDITIONS:
        s = by_cond[cond]
        per = " ".join(f"{r.split('_')[-1]}={s['by_robot'][r]['strict']}/10" for r in ROBOTS)
        print(
            f"  {cond:18s}: strict={s['strict']:2d}/40  no_drop={s['no_drop']:2d}/40  "
            f"T1={s['booster_t1_strict']:2d}/10  ({per})"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=ROBOTS)
    ap.add_argument("--seeds", default="600,601,602,603,604,605,606,607,608,609")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.worker:
        run_worker(args.worker, seeds)
        return
    # Launch all 4 robots in parallel on CPU
    procs = []
    for robot in ROBOTS:
        env = {**os.environ, "CBWBT_ROBOT": robot}
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "worlds.cross_load.causal",
                    "--worker",
                    robot,
                    "--seeds",
                    args.seeds,
                ],
                env=env,
            )
        )
    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise SystemExit(f"Worker failed: {codes}")
    compile_results()


if __name__ == "__main__":
    main()

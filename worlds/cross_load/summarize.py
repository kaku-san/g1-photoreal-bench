"""Independent score and hash checks against the public trajectories, no simulator needed."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/cross_load"
NAMES = {
    "booster_k1": "Booster K1",
    "unitree_g1": "Unitree G1",
    "unitree_h1_2": "Unitree H1-2",
    "booster_t1": "Booster T1",
}
ARMS = ("stock", "residual")
MODES = ("rigid_load", "sliding_load")


def verify(name, freeze):
    results = []
    with (OUT / f"{name}.csv").open() as f:
        for r in csv.DictReader(f):
            fpath = OUT / r["trajectory"]
            assert hashlib.sha256(fpath.read_bytes()).hexdigest() == r["sha256"]
            code = freeze[r["controller"]]
            assert code["source_sha256"] == r["source_sha256"] and code[
                "source_bytes"
            ] == int(r["source_bytes"])
            with np.load(fpath) as tr:
                x = tr["metrics"]
                n = tr["normals"]
                assert (
                    len(x)
                    == int(r["ticks"])
                    == len(n)
                    == len(tr["qpos"])
                    == len(tr["tau"])
                )
                assert all(
                    np.isfinite(tr[k]).all()
                    for k in ("forces", "qpos", "tau", "observer", "normals")
                )
                missing = (n[:, 2:] <= 0.1).any(axis=1)
                if r["condition"] == "empty":
                    missing[:] = False
                assert 5 * missing.sum() == int(r["gap_ms"])
                end_indices = np.flatnonzero(np.r_[True, ~missing, True])
                assert 5 * max(np.diff(end_indices) - 1) == int(r["max_gap_ms"])
                assert int(r["first_gap_ms"]) == (
                    np.argmax(missing) * 5 if missing.any() else -1
                )
                angle = (
                    np.degrees(np.unwrap(np.radians(x[:, 2].astype(float))))[-1]
                    - x[0, 2]
                )
                assert abs(angle - float(r["turn_deg"])) < 0.01
                assert (
                    abs(float(x[:, 8:10].sum(0).max() * 5) - float(r["slip_mm"])) < 0.05
                )
                assert np.isnan(x[:, 7]).sum() * 5 == int(r["no_support_ms"])
                assert bool(
                    x[:, 1].min() > 0.55 and x[:, 0].min() > 0.56 * x[0, 0]
                ) == (r["standing"] == "True")
                assert len(x) == 1280 or r["complete"] == "False"
                assert abs(x[:, 3].max() - float(r["peak_tilt_deg"])) < 0.001
                assert bool(x[:, 6].any()) == (r["other_contact"] == "True")
                assert bool(x[:, 5].any()) <= (r["drop"] == "True")
                assert abs(float(np.nanmin(x[:, 7])) - float(r["min_margin_mm"])) < 0.01
                assert (r["pass_strict"] == "True") == (
                    r["motion"] == "True"
                    and r["drop"] == "False"
                    and not missing.any()
                    and not x[:, 6].any()
                    and max(x[:, 3]) <= 25
                )
                if r["condition"] == "sliding_load":
                    assert (
                        abs(
                            1000 * abs(tr["qpos"][:, -1]).max()
                            - float(r["slider_peak_mm"])
                        )
                        < 0.01
                    )
                if r["controller"] == "residual" and r["condition"] != "empty":
                    # After a 0.5 s settling interval, only while continuously supported.
                    ticks = int(r["first_gap_ms"])
                    stop = len(x) // 4 if ticks < 0 else ticks // 20
                    if stop > 25:
                        r["mass_error"] = float(
                            abs(
                                tr["observer"][25:stop, 0] - float(r["payload_kg"])
                            ).mean()
                        )
            r["pct"] = round(100 * float(r["payload_kg"]) / float(r["kg"]))
            results.append(r)
    return results


def counts(rows):
    def n(key):
        return sum(r[key] == "True" for r in rows)

    med = lambda key: round(float(np.median([float(r[key]) for r in rows])), 2)
    return {
        "trials": len(rows),
        "strict": n("pass_strict"),
        "motion": n("motion"),
        "standing": n("standing"),
        "drops": n("drop"),
        "any_gap": sum(int(r["gap_ms"]) > 0 for r in rows),
        "nonpad": n("other_contact"),
        "over_tilt": sum(float(r["peak_tilt_deg"]) > 25 for r in rows),
        "median_min_margin_mm": med("min_margin_mm"),
        "median_slip_mm": med("slip_mm"),
        "median_peak_tilt_deg": med("peak_tilt_deg"),
        "median_max_gap_ms": med("max_gap_ms"),
    }


def sensitivity(rows):
    patched = [
        r
        for r in rows
        if r["condition"] == "sliding_load" and r["controller"] == "residual"
    ]

    def eligible(r):
        return (
            r["motion"] == "True"
            and r["drop"] == "False"
            and r["other_contact"] == "False"
            and float(r["peak_tilt_deg"]) <= 25
        )

    return {
        "n": len(patched),
        "strict": sum(eligible(r) and int(r["max_gap_ms"]) == 0 for r in patched),
        "max_5ms": sum(eligible(r) and int(r["max_gap_ms"]) <= 5 for r in patched),
        "no_drop": sum(r["drop"] == "False" for r in patched),
    }


def compare(rows):
    return {a: counts([r for r in rows if r["controller"] == a]) for a in ARMS}


def chart(summary, name="cross-load-results.svg", legend="Soft stops   /   200 Hz"):
    rows = summary["by_robot"]
    ink = "#112535"
    muted = "#4b6171"
    pieces = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="664" viewBox="0 0 1280 664" role="img"><title>Cross-embodiment carry results, ten paired trials per group</title>'
    ]

    def rect(x, y, w, h, col, rad=0):
        pieces.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{col}"/>'
        )

    def text(x, y, s, size=20, col=ink, weight=400):
        pieces.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-family="Helvetica,Arial,sans-serif" font-weight="{weight}" fill="{col}">{s}</text>'
        )

    rect(0, 0, 1280, 664, "#f6f7f5")
    text(
        45,
        47,
        "G1–WORLDBENCH     /     FREE-CONTACT CARRY                              "
        + legend,
        17,
        muted,
        600,
    )
    text(45, 108, "Who held the carton through the turn?", 45, ink, 700)
    text(
        45,
        151,
        "Each square is one matched start. Filled squares passed every check, including continuous grip.",
        22,
    )
    for x, label in [
        (46, "ROBOT"),
        (330, "CONTROLLER"),
        (575, "RIGID CORE"),
        (919, "SLIDING CORE"),
    ]:
        text(x, 201, label, 16, muted, 700)
    for i, (robot, label) in enumerate(NAMES.items()):
        y = 220 + i * 91
        rect(31, y, 1213, 85, "#e2edf5" if i == 3 else "#fff", 6)
        text(46, y + 35, label, 24, ink, 700)
        text(
            46,
            y + 64,
            ("Held out" if i == 3 else "Development")
            + "  ·  "
            + f"{rows[robot]['kg']:.1f} kg",
            17,
            muted,
        )
        for j, a in enumerate(ARMS):
            yy = y + 14 + j * 35
            text(330, yy + 17, ["Original", "With grip feedback"][j], 19, ink, 500)
            for col, mode in enumerate(MODES):
                cell = rows[robot][mode][a]
                x = 575 + 344 * col
                for k, passed in enumerate(cell["pass_by_seed"]):
                    rect(
                        x + k * 23,
                        yy,
                        19,
                        19,
                        ("#13786c" if j == 1 else "#335f9c") if passed else "#d8e0e5",
                        3,
                    )
                text(x + 241, yy + 17, str(cell["strict"]) + "/10", 19, ink, 600)
    text(
        46,
        616,
        "Seeds 300–309 in order. Payloads repeat 5%, 8% and 12% of robot mass. Both versions use the same starts.",
        19,
        muted,
    )
    text(
        46,
        646,
        "Simulated squat, 90° pivot and weight shift. The T1 was excluded from loaded development.",
        19,
        muted,
    )
    (ROOT / "gallery" / name).write_text("\n".join(pieces + ["</svg>"]) + "\n")


def main():
    freeze = json.loads((OUT / "freeze.json").read_text())
    initial = verify("baseline", freeze)
    paired = verify("paired", freeze)
    assert len(initial) == 90 and len(paired) == 180
    loaded = [r for r in paired if r["condition"] != "empty"]
    keys = {(r["robot"], r["condition"], r["seed"]) for r in paired}
    assert len(keys) == 90
    for k in keys:
        twins = [r for r in paired if (r["robot"], r["condition"], r["seed"]) == k]
        assert len(twins) == 2 and {r["controller"] for r in twins} == set(ARMS)
        assert all(twins[0][v] == twins[1][v] for v in ["mu", "kg", "payload_kg"])
        with (
            np.load(OUT / twins[0]["trajectory"]) as left,
            np.load(OUT / twins[1]["trajectory"]) as right,
        ):
            np.testing.assert_array_equal(left["qpos"][0], right["qpos"][0])
    by_robot = {}
    for robot in NAMES:
        cases = [r for r in loaded if r["robot"] == robot]
        row = by_robot[robot] = {"kg": float(cases[0]["kg"])}
        for mode in MODES:
            trials = [r for r in cases if r["condition"] == mode]
            row[mode] = compare(trials)
            for a in ARMS:
                trial = sorted(
                    (r for r in trials if r["controller"] == a),
                    key=lambda r: int(r["seed"]),
                )
                assert [int(r["seed"]) for r in trial] == list(range(300, 310))
                row[mode][a]["pass_by_seed"] = [
                    r["pass_strict"] == "True" for r in trial
                ]
    errors = [r["mass_error"] for r in loaded if "mass_error" in r]
    summary = {
        "frozen": freeze,
        "trajectories": len(initial) + len(paired),
        "development_baseline": {
            m: counts([r for r in initial if r["condition"] == m])
            for m in ("empty", *MODES)
        },
        "fresh_loaded": compare(loaded),
        "gap_sensitivity": sensitivity(loaded),
        "by_robot": by_robot,
        "empty_T1": compare([r for r in paired if r["condition"] == "empty"]),
        "by_payload_percent": {
            str(p): compare([r for r in loaded if r["pct"] == p]) for p in [5, 8, 12]
        },
        "observer": {
            "post_500ms_before_first_gap_n": len(errors),
            "median_per_trial_mass_mae_kg": round(float(np.median(errors)), 4),
        },
        "peak_slider_mm": max(float(r["slider_peak_mm"]) for r in paired),
        "simulator": "MuJoCo 3.11.0, 200 Hz",
        "controller": "CBWBT 50 Hz. Residual adds an ideal 200 Hz drive loop.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    chart(summary)
    print("Verified", len(initial) + len(paired), "runs.", summary["fresh_loaded"])
    for robot, row in by_robot.items():
        print(
            robot,
            *[
                [
                    row[m]["residual"][key]
                    for key in [
                        "strict",
                        "drops",
                        "motion",
                        "any_gap",
                        "nonpad",
                        "over_tilt",
                    ]
                ]
                for m in MODES
            ],
        )


if __name__ == "__main__":
    main()

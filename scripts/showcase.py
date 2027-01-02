"""Regenerate the showcase's offline JSON fixture and media bundle from audited recordings."""

import csv
import json
import re
from pathlib import Path
from shutil import copyfile

import numpy as np

from worlds.cross_load.audit import sha
from worlds.cross_load.summarize import OUT


def main():
    docs = Path("docs")
    (docs / "media").mkdir(exist_ok=True)
    rows = []
    for robot, name in [
        ("booster_k1", "Booster K1"),
        ("unitree_g1", "Unitree G1"),
        ("booster_t1", "Booster T1"),
        ("unitree_h1_2", "Unitree H1-2"),
    ]:
        f = OUT / f"stops/paired/{robot}-300-sliding_load-residual.npz"
        with np.load(f) as z:
            palms = z["normals"][:, 2:]
            k = int(np.flatnonzero(palms.min(1) <= 0.1)[0])
            assert palms[k].min() == 0 and palms[k + 1].min() > 0.1
            rows.append(
                {
                    "name": name,
                    "file": f.name,
                    "tick": k,
                    "points": palms[k - 10 : k + 11].astype(float).round(3).tolist(),
                }
            )

    with (OUT / "stops/paired.csv").open() as f:
        byfile = {Path(d["trajectory"]).name: d for d in csv.DictReader(f)}
    for r in rows:
        meta = byfile[r["file"]]
        assert sha(OUT / meta["trajectory"]) == meta["sha256"]
        r["mass"] = round(float(meta["kg"]), 1)

    result = json.loads((OUT / "v2/summary.json").read_text())
    panels = []
    for panel in ["fresh", "original"]:
        arms = []
        for controller in ["stock", "residual", "v2", "learned"]:
            arm = result[panel][controller]
            arms.append(
                [arm[k]["strict"] for k in ("loaded", "rigid_load", "sliding_load")]
                + [arm["loaded"]["no_drop"], arm["booster_t1"]["strict"]]
            )
        panels.append(arms)

    # Round 2 pre-loss TCN fresh replication panel (seeds 900-909)
    carry_r2 = json.loads(Path("results/refinement/carry-r2-summary.json").read_text())
    assert sha(Path("results/refinement/carry-r2.csv")) == carry_r2["csv_sha256"]
    r2_900 = carry_r2["900"]
    panels.append(
        [
            [
                r2_900[k]["strict"],
                r2_900[k]["rigid"],
                r2_900[k]["sliding"],
                r2_900[k]["no_drop"],
                r2_900[k]["t1"],
            ]
            for k in ("v2", "learned", "shock-r2")
        ]
    )

    # Causal contact-physics study (40 matched sliding starts, frozen v2)
    causal = json.loads((OUT / "causal/summary.json").read_text())
    assert sha(OUT / "causal/panel_600.csv") == causal["sha256"]["panel_600.csv"]
    causal_rows = [
        [
            key,
            causal["by_condition"][key]["strict"],
            causal["by_condition"][key]["no_drop"],
            causal["by_condition"][key]["booster_t1_strict"],
            causal["by_condition"][key]["by_robot"]["booster_k1"]["strict"],
            causal["by_condition"][key]["by_robot"]["unitree_g1"]["strict"],
            causal["by_condition"][key]["by_robot"]["unitree_h1_2"]["strict"],
        ]
        for key in ("hard_ice", "soft_palms", "foam_bumper", "cardboard_friction")
    ]

    # Cafe Round 1 baseline + Rounds 2-4 refinement progression (all 100 matched starts)
    cafe = json.loads(Path("results/cafe_neural_summary.json").read_text())
    assert sha(Path("results/cafe_neural_eval.csv")) == cafe["scores_sha256"]
    cafe_r2 = json.loads(Path("results/refinement/cafe-r2-summary.json").read_text())
    cafe_r3 = json.loads(Path("results/refinement/cafe-r3-summary.json").read_text())
    cafe_r4 = json.loads(Path("results/refinement/cafe-r4-summary.json").read_text())
    assert sha(Path("results/refinement/cafe-r2.csv")) == cafe_r2["csv_sha256"]
    assert sha(Path("results/refinement/cafe-r3.csv")) == cafe_r3["csv_sha256"]
    assert sha(Path("results/refinement/cafe-r4.csv")) == cafe_r4["csv_sha256"]

    cafe_rounds = {}
    for size in ("100", "30"):
        b = cafe["matched"][size]
        r2 = cafe_r2["matched"][size]
        r3 = cafe_r3["matched"][size]
        r4 = cafe_r4["matched"][size]
        cafe_rounds[size] = {
            "rows": [
                ["Original RGB ACT (R1)", b["ACT"]["opposing_lift"], b["ACT"]["clean_landing"], b["ACT"]["strict"]],
                ["Vision heuristic", b["vision"]["opposing_lift"], b["vision"]["clean_landing"], b["vision"]["strict"]],
                ["Lower map (R2)", r2["map"]["opposing_lift"], r2["map"]["clean_landing"], r2["map"]["strict"]],
                ["Lower map + ACT (R2)", r2["half"]["opposing_lift"], r2["half"]["clean_landing"], r2["half"]["strict"]],
                ["Reactive oracle", b["heuristic"]["opposing_lift"], b["heuristic"]["clean_landing"], b["heuristic"]["strict"]],
                ["Overhead map (R3/R4)", r3["map"]["opposing_lift"], r3["map"]["clean_landing"], r3["map"]["strict"]],
                ["Overhead map + ACT (R3)", r3["full"]["opposing_lift"], r3["full"]["clean_landing"], r3["full"]["strict"]],
                ["Overhead map + ACT avg (R4)", r4["full"]["opposing_lift"], r4["full"]["clean_landing"], r4["full"]["strict"]],
            ]
        }

    data = json.dumps(
        {
            "traces": rows,
            "panels": panels,
            "causal": causal_rows,
            "vcrit": causal["vcrit_solref_010"],
            "cafe": cafe_rounds,
        },
        separators=(",", ":"),
    )
    index = docs / "index.html"
    html = re.sub(
        r'(<script id="record" type="application/json">).*?(</script>)',
        lambda m: m[1] + data + m[2],
        index.read_text(),
    )
    index.write_text(html)
    for p in re.findall(r'(?:src|href|poster)="media/([^"]+)"', html) + [
        "mystery-pairs.svg",
        "mystery-packing.svg",
        "cross-load-causal.svg",
    ]:
        src = (
            Path("frames/cross-bounded/lineup/0000.png")
            if p == "start.png"
            else Path("gallery") / p
        )
        dst = docs / "media" / p
        if src.exists() and (not dst.exists() or sha(src) != sha(dst)):
            copyfile(src, dst)
        elif not dst.exists():
            raise FileNotFoundError(src)


if __name__ == "__main__":
    main()

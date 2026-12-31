"""Regenerate the showcase's small, offline JSON fixture from audited recordings."""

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
    import csv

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
    # Only aggregate claims backed by the current signed-off CSV are displayed.
    cafe = json.loads(Path("results/cafe_neural_summary.json").read_text())
    assert sha(Path("results/cafe_neural_eval.csv")) == cafe["scores_sha256"]
    data = json.dumps(
        {"traces": rows, "panels": panels, "cafe": cafe["matched"]},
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

"""Rebuild the figures and paired outcomes from public scorecards alone."""

import json
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape
from scripts.verify_release import rows, validate
from core.leaderboard import PAIRS, GROUPS

MINT, GOLD, RED, WHITE, GRAY, TRACK = (
    "#85f3ce",
    "#ffca72",
    "#ff967d",
    "#f3f8f8",
    "#b1c4cc",
    "#27404d",
)


class Figure:
    def __init__(self, title, h):
        self.s = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {h}" width="1200" height="{h}">',
            f"<title>{escape(title)}</title>",
            f'<rect rx="22" width="1200" height="{h}" fill="#08151f"/>',
        ]
        self.label(40, 49, "G1 WORLDBENCH     /     SIMULATION", MINT, 18, 700)
        self.label(40, 109, title, WHITE, 40, 700)

    def label(self, x, y, value, col=WHITE, sz=22, weight=400):
        self.s.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{sz}" font-weight="{weight}" fill="{col}">{escape(str(value))}</text>'
        )

    def mark(self, x, y, width, height, color, r=4):
        self.s.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{r}" fill="{color}"/>'
        )

    def save(self, name):
        Path("gallery", name + ".svg").write_text("\n".join(self.s + ["</svg>"]) + "\n")


def main():
    validate()
    trials = rows("trials")
    pairs = rows("paired")
    out = {}
    for world, modes in GROUPS.items():
        g = [p for p in pairs if p["world"] == world]
        lat = [float(p["latency_s"]) for p in g if p["latency_s"]]
        stats = out[world] = dict(
            n=len(g),
            solo=sum(p["solo"] == "True" for p in g),
            supervised=sum(p["supervised"] == "True" for p in g),
            accepted=sum(p["reply"] == "accepted" for p in g),
            changed=sum(bool(p["first_changed_command_s"]) for p in g),
            gains=[
                int(p["seed"])
                for p in g
                if p["solo"] == "False" and p["supervised"] == "True"
            ],
            losses=[
                int(p["seed"])
                for p in g
                if p["solo"] == "True" and p["supervised"] == "False"
            ],
            median_response_s=round(median(lat), 3),
            median_wall_s=round(median(float(p["elapsed_s"]) for p in g), 3),
        )
        stats["speed_flags"] = {}
        for mode in modes:
            sample = [p for p in trials if p["mode"] == mode and p["world"] == world]
            stats["speed_flags"][mode] = {
                "trials_over_limit": sum(
                    int(p["speed_over_frames"]) > 0 for p in sample
                ),
                "max_ratio": max(float(p["peak_speed_ratio"]) for p in sample),
            }
    cafe = {
        m: {
            int(t["seed"]): t for t in trials if t["world"] == "cafe" and t["mode"] == m
        }
        for m in ["oracle", "vision", "heuristic"]
    }
    fig = Figure("What changed across the same 100 café starts?", 475)
    fig.label(
        40,
        151,
        "Each square is one trial. Read left to right from seed 100 to 199.",
        GRAY,
    )
    for x, color, label in [
        (40, MINT, "Pass"),
        (175, RED, "Hit clutter"),
        (363, GOLD, "Support gap"),
        (580, "#c0a1ff", "Both failures"),
    ]:
        fig.mark(x, 182, 18, 18, color)
        fig.label(x + 28, 199, label, WHITE, 20)
    for i, (m, g) in enumerate(cafe.items()):
        n = sum(p["verified"] == "True" for p in g.values())
        label = ["Known position", "Camera tracking", "High approach + force"][i]
        y = 262 + 66 * i
        fig.label(40, y, label, WHITE, 22, 700)
        for j, s in enumerate(sorted(g)):
            p = g[s]
            hit, drop = int(p["collision_steps"]) > 0, int(p["unsupported_steps"]) > 0
            assert (p["verified"] == "True") == (not (hit or drop))
            fig.mark(
                304 + 7.52 * j,
                y - 23,
                6.25,
                31,
                ("#c0a1ff" if hit else GOLD) if drop else (RED if hit else MINT),
                2,
            )
        fig.label(1078, y, f"{n} / 100", WHITE, 23, 700)
        out["cafe"][m] = dict(
            hits=sum(int(p["collision_steps"]) > 0 for p in g.values()),
            gaps=sum(int(p["unsupported_steps"]) > 0 for p in g.values()),
            spills=sum(int(p["spills"]) for p in g.values()),
            wins_vs_oracle=sum(
                p["verified"] > cafe["oracle"][s]["verified"] for s, p in g.items()
            ),
            losses_vs_oracle=sum(
                p["verified"] < cafe["oracle"][s]["verified"] for s, p in g.items()
            ),
        )
    fig.label(
        40,
        448,
        "The high approach uses the true glass position and wrist feedback. All three methods kept every bean.",
        GRAY,
        20,
    )
    fig.save("cafe-stress")
    fig = Figure("Did Astra change the outcome?", 522)
    fig.label(
        40,
        151,
        "One camera review at the start. Each row compares the same controller and starting scenes.",
        GRAY,
    )
    for x, label in [
        (40, "Task"),
        (280, "Solo passes"),
        (482, "With Astra"),
        (690, "On time"),
        (840, "Gained"),
        (1000, "Lost"),
    ]:
        fig.label(x, 215, label, GRAY, 21, 700)
    for i, (world, label) in enumerate(
        [("cafe", "Café"), ("warehouse", "Warehouse"), ("server_rack", "Rack")]
    ):
        r = out[world]
        n = r["n"]
        y = 274 + i * 77
        fig.label(40, y, label, WHITE, 25, 700)
        for x, k, color in [
            (280, "solo", WHITE),
            (482, "supervised", MINT),
            (690, "accepted", GOLD),
        ]:
            fig.label(x, y, f"{r[k]} / {n}", color, 23, 700)
            fig.mark(x, y + 12, 125, 6, TRACK)
            if r[k]:
                fig.mark(x, y + 12, 125 * r[k] / n, 6, color)
        for x, k in [(840, "gains"), (1000, "losses")]:
            fig.label(
                x,
                y,
                ", ".join(str(s) for s in r[k]) or "None",
                WHITE if not r[k] else (RED if k == "losses" else MINT),
            )
    fig.label(
        40,
        496,
        "Gained and lost list seed IDs. Late replies leave the robot on its local controller.",
        GRAY,
        20,
    )
    fig.save("supervision")
    Path("results/worldbench_stats.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()

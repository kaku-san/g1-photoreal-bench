"""Standalone accessible SVG figures. Reads only public score summaries."""

import json
from html import escape
from pathlib import Path

from scripts.mystery_results import KINDS, MODES, OUT

DARK = "#091522"
PAPER = "#f4f5ed"
MUTED = "#adbed1"
GREEN = "#85f3ce"
AMBER = "#ffc968"
CORAL = "#ff8d77"
RULE = "#345062"
NAMES = [
    "Standard grip",
    "Stronger grip",
    "Live load",
    "Short lift",
    "Weight estimate",
    "Grip reflex",
]
GROUPS = [
    "Light",
    "Heavy",
    "Off-center",
    "Sliding",
    "Slippery",
    "Fragile",
    "Spring load",
    "Mixed",
    "Dense",
    "Combined",
]


class Page:
    def __init__(self, title, desc, height):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 {height}" role="img" aria-labelledby="t d"><title id="t">{escape(title)}</title><desc id="d">{escape(desc)}</desc>'
        ]
        self.rect(0, 0, 1280, height, DARK)

    def rect(self, x, y, w, h, c, r=0):
        self.items.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>'
        )

    def text(
        self, x, y, label, size=21, c=PAPER, weight=400, align="start", mono=False
    ):
        family = "monospace" if mono else "Arial, Helvetica, sans-serif"
        self.items.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-family="{family}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{escape(str(label))}</text>'
        )

    def save(self, name):
        Path("gallery/" + name + ".svg").write_text(
            "\n".join(self.items + ["</svg>"]) + "\n"
        )


def performance(stats):
    p = Page(
        "Six ways to carry a sealed carton",
        "Clean transfers per controller. Each column under a carton type contains 100 paired trials.",
        842,
    )
    p.text(44, 50, "G1-WORLDBENCH   /   01     PERFORMANCE", 18, GREEN, 700, mono=True)
    p.text(44, 108, "Same 1,000 cartons. Six grip strategies.", 46, PAPER, 700)
    p.text(
        44,
        150,
        "Each bar counts transfers that passed every check. Gold adds verified transfers above the force budget.",
        23,
        MUTED,
    )
    for x, s in [
        (44, "Controller"),
        (336, "0"),
        (680, "500"),
        (1020, "1,000"),
        (1180, "Clean"),
    ]:
        p.text(x, 206, s, 19, MUTED, 600, "start" if x == 44 else "middle")
    for x in (336, 680, 1020):
        p.rect(x, 218, 1, 268, RULE)
    for i, m in enumerate(MODES):
        row = stats["controllers"][m]
        y = 240 + i * 45
        p.text(44, y + 7, NAMES[i], 23, PAPER, 600)
        p.rect(336, y - 10, 684, 20, "#172e3e")
        p.rect(336, y - 10, 0.684 * row["clean"], 20, GREEN)
        p.rect(
            336 + 0.684 * row["clean"], y - 10, 0.684 * row["too_hard_only"], 20, AMBER
        )
        p.text(1180, y + 7, f"{row['clean'] / 10:.1f}%", 24, GREEN, 600, "middle", True)
    p.rect(44, 504, 1192, 1, RULE)
    p.text(44, 547, "Clean transfers out of 100 in each family", 25, PAPER, 700)
    for j, k in enumerate(KINDS):
        x = 303 + j * 97
        p.text(x + 45, 586, GROUPS[j], 17, MUTED, 600, "middle")
        for i, m in enumerate(MODES):
            n = stats["controllers"][m]["families"][k]
            y = 603 + 34 * i
            if not j:
                p.text(44, y + 22, NAMES[i], 19, PAPER)
            hue = ["#302633", "#583938", "#98534a", "#f8bd78", "#9cddc1", "#68dbb2"][
                min(n // 20, 5)
            ]
            p.rect(x, y, 90, 30, hue, 3)
            p.text(
                x + 45, y + 22, n, 19, DARK if n >= 60 else PAPER, 700, "middle", True
            )
    p.save("mystery-results")


def contrasts(stats):
    p = Page(
        "What each change added",
        "Paired percentage point changes in clean transfers. Lines show within-family bootstrap intervals. Positive values favor the new method.",
        615,
    )
    p.text(
        44,
        47,
        "G1-WORLDBENCH   /   02     PAIRED DIFFERENCES",
        18,
        GREEN,
        700,
        mono=True,
    )
    p.text(44, 103, "Which changes actually helped?", 43, PAPER, 700)
    p.text(
        44,
        147,
        "Each pair faced identical cartons. A gain turns a failure into a clean transfer. A loss does the reverse.",
        22,
        MUTED,
    )
    labels = [
        "Live load vs standard",
        "Live load vs stronger",
        "Short lift vs live load",
        "Estimate vs short lift",
        "Reflex vs estimate",
    ]
    limit = max(2, int(max(abs(k) for r in stats["tests"] for k in r["ci95_pp"])) + 1)

    def x(v):
        return round(881 + v * 171 / limit, 2)

    for left, s in [
        (44, "Change"),
        (361, "Gains"),
        (456, "Losses"),
        (583, "Net"),
        (710, f"−{limit} pp"),
        (881, "0"),
        (1052, f"+{limit} pp"),
        (1169, "Adj. p"),
    ]:
        p.text(left, 203, s, 19, MUTED, 600, "middle" if left != 44 else "start")
    p.rect(881, 218, 2, 268, MUTED)
    for i, r in enumerate(stats["tests"]):
        y = 249 + 54 * i
        pp = r["difference_pp"]
        a, b = r["ci95_pp"]
        hue = GREEN if pp > 0 else CORAL if pp < 0 else MUTED
        p.text(44, y + 7, labels[i], 21, PAPER, 600)
        for left, val, color in [
            (361, r["gains"], GREEN),
            (456, r["losses"], CORAL),
            (583, f"{pp:+.1f} pp", PAPER),
            (1169, "<0.001" if r["holm_p"] < 0.001 else f"{r['holm_p']:.3f}", PAPER),
        ]:
            p.text(left, y + 7, val, 20, color, 600, "middle", True)
        p.rect(x(a), y - 2, x(b) - x(a), 4, hue)
        for end in (a, b):
            p.rect(x(end) - 1, y - 8, 2, 16, hue)
        p.rect(x(pp) - 8, y - 8, 16, 16, hue, 8)
    p.rect(44, 506, 1192, 1, RULE)
    p.text(
        44,
        547,
        "Dots show the difference in percentage points (pp). Lines show 95% paired bootstrap intervals.",
        21,
        PAPER,
    )
    p.text(
        44,
        582,
        "Right of zero favors the first strategy. Exact two-sided tests use the Holm correction for five comparisons.",
        20,
        MUTED,
    )
    p.save("mystery-pairs")


if __name__ == "__main__":
    data = json.loads((OUT / "stats.json").read_text())
    performance(data)
    contrasts(data)

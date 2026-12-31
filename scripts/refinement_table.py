"""Refresh paired café tables from locally re-audited, hash-checked CSVs only."""

import csv
import json
from pathlib import Path

from scripts.hf_private import digest

BASE = Path("results/refinement")


def read(p):
    return json.loads(p.read_text())


def update():
    original = Path("results/cafe_neural_eval.csv")
    assert (
        digest(original)
        == read(original.with_name("cafe_neural_summary.json"))["scores_sha256"]
    )
    refs = list(csv.DictReader(original.open()))
    text = [
        "## Matched café results",
        "",
        "Each row uses the same starts within its panel. A clean landing requires a stable cup, correct tray placement, no spills and no clutter contact. Strict scoring adds the original grip, support and release checks. Each camera-aligned controller uses a quadratic map from the measured rim position and task time to 31 joint commands. Only the rows marked **+ ACT** add neural corrections to that map.",
        "",
    ]
    panels = []
    for f in sorted(BASE.glob("cafe-r*-summary.json")):
        o = read(f)
        name = f.name.split("-summary")[0]
        path = f.with_name(name + ".csv")
        assert digest(path) == o["csv_sha256"]
        rows = list(csv.DictReader(path.open()))
        n = max(map(int, o["matched"]))
        a = o["selection"]["arm"]
        title = {
            "default": "Lower approach",
            "overhead": "Overhead approach",
            "smooth": "Overhead with temporal averaging",
        }[o["fit"]["variant"]]
        panels.append((name, n, a, rows))
        text.extend(
            [
                f"### {name} · {title}",
                "",
                f"**{n} matched starts**, seeds 100–{99 + n}. The target is 100 pairs. {o['unpaired']} additional unmatched attempts are excluded. The first 30, when available, are a subset. Validation used seeds 80–89 and selected a correction multiplier of {o['selection']['gain']}.",
                "",
                f"[Rows]({path.name}) · [Training metadata, validation and counts]({f.name})",
                "",
            ]
        )
        for size in sorted(map(int, o["matched"]), reverse=True):
            text.extend(
                [
                    f"| Controller · {size} starts | Opposing lift | Clean | Strict |",
                    "|---|---:|---:|---:|",
                ]
            )
            combined = {}
            for mode, label, data in [
                ("ACT", "Original ACT", refs),
                ("vision", "Vision heuristic", refs),
                ("heuristic", "Reactive with exact rim", refs),
                ("oracle", "Plain oracle", refs),
                ("map", "Fitted map", rows),
                (a, "Fitted map **+ ACT**", rows),
            ]:
                sub = {
                    int(r["seed"]): r
                    for r in data
                    if 100 <= int(r["seed"]) < 100 + size and r["mode"] == mode
                }
                assert len(sub) == size
                stats = [
                    sum(r[k] == "True" for r in sub.values())
                    for k in ("opposing_lift", "clean_landing", "strict")
                ]
                text.append(f"| {label} | {stats[0]} | {stats[1]} | {stats[2]} |")
                combined[mode] = {
                    seed for seed, r in sub.items() if r["strict"] == "True"
                }
            text.extend(
                [
                    "",
                    f"Under the strict rule, ACT rescued {len(combined[a] - combined['map'])} starts that the map failed and lost {len(combined['map'] - combined[a])} that the map passed.",
                    "",
                ]
            )
    if len(panels) > 1:
        common = min(n for _, n, _, _ in panels)
        comparison = [
            "### Where did the failures move?",
            "",
            f"These counts use the same {common} starts in every round, seeds 100–{99 + common}. Contact and support columns count trials with at least one such event. They can overlap. The last column compares each controller with its previous round. A gain means a failure became a strict pass. A loss means a pass became a failure.",
            "",
            "| Round | Controller | Clutter contact | Support gap | Clean | Strict | Strict gains / losses |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        previous = {}
        for name, _, arm, data in panels:
            for mode, label in (("map", "Map"), (arm, "Map + ACT")):
                subset = {
                    int(r["seed"]): r
                    for r in data
                    if r["mode"] == mode and 100 <= int(r["seed"]) < 100 + common
                }
                assert len(subset) == common
                passed = {i for i, r in subset.items() if r["strict"] == "True"}
                change = "—"
                if label in previous:
                    old = previous[label]
                    change = f"{len(passed - old)} / {len(old - passed)}"
                previous[label] = passed
                contact = sum(int(r["collision_steps"]) > 0 for r in subset.values())
                gap = sum(int(r["unsupported_steps"]) > 0 for r in subset.values())
                clean = sum(r["clean_landing"] == "True" for r in subset.values())
                comparison.append(
                    f"| {name} | {label} | {contact} | {gap} | {clean} | {len(passed)} | {change} |"
                )
        text[4:4] = comparison + [""]
    text.extend(
        [
            "The new systems use depth, calibration, a colored rim and a time-indexed movement fit. Comparing them with the original RGB policy measures all these changes together. The comparison with the map alone isolates the contribution of the ACT correction. The original baselines are archived. These results do not establish performance on hardware or on cups without a marked rim.",
            "",
        ]
    )
    page = BASE / "README.md"
    before = page.read_text().split("## Matched café results")[0].rstrip()
    page.write_text(before + "\n\n" + "\n".join(text))
    files = (
        [
            Path("scripts") / (n + ".py")
            for n in (
                "refine_cafe",
                "refine_overhead",
                "cafe_high_demos",
                "refine_shock",
                "round_job",
                "round_carry",
                "round_status",
                "report_round",
                "refinement_table",
            )
        ]
        + [Path("scripts/round_carry.sh"), page]
        + sorted(BASE.glob("*.csv"))
        + sorted(BASE.glob("*.json"))
    )
    (BASE / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p}\n" for p in files))


if __name__ == "__main__":
    update()

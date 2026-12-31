"""Check the four-way controlled intervention and rebuild the public figure."""

import csv
import json
import sys

import numpy as np

from core.record import dump, sha
from scripts.mystery_charts import GREEN, MUTED, PAPER, RULE, Page
from scripts.mystery_interaction import ARMS, DAMPING, SEEDS
from scripts.mystery_results import OUT, paired
from worlds.mystery.scene import sample


def analyze():
    with (OUT / "interaction.csv").open() as f:
        rows = list(csv.DictReader(f))
    blocks = {(int(r["seed"]), r["arm"]): r for r in rows}
    assert len(rows) == len(blocks) == 120
    for s in SEEDS:
        spec = sample(s)
        assert len({blocks[s, m]["state0"] for m in ARMS}) == 1
        for m in ARMS:
            r = blocks[s, m]
            grip = m in ("pads", "both")
            damp = m in ("damped", "both")
            assert r["driver"] == sha("scripts/mystery_interaction.py")
            assert abs(float(r["mass_kg"]) - spec["mass"]) < 1e-8
            assert int(r["pad_priority"]) == (3 if grip else 1)
            assert (
                abs(
                    float(r["damper_Ns_per_m"]) - (DAMPING if damp else spec["damping"])
                )
                < 1e-12
            )
            assert (
                abs(float(r["pad_box_friction"]) - (1.24 if grip else spec["friction"]))
                < 1e-6
            )
            assert (r["clean"] == "True") == (
                r["verified"] == "True"
                and r["rail_ok"] == "True"
                and float(r["peak_50ms_N"]) <= spec["force_limit"]
            )
    flags = {
        m: np.array([int(blocks[s, m]["clean"] == "True") for s in SEEDS]) for m in ARMS
    }
    summary = {}
    for m in ARMS:
        summary[m] = {
            "clean": int(flags[m].sum()),
            "no_gap": sum(int(blocks[s, m]["unsupported_steps"]) == 0 for s in SEEDS),
            "placed": sum(blocks[s, m]["released_on_shelf"] == "True" for s in SEEDS),
            "median_travel_mm": float(
                np.median([float(blocks[s, m]["load_travel_mm"]) for s in SEEDS])
            ),
            "seeds": [s for i, s in enumerate(SEEDS) if flags[m][i]],
        }
    draws = np.random.default_rng(7903).integers(30, size=(10000, 30))
    difference = flags["both"] - flags["pads"] - flags["damped"] + flags["original"]
    return {
        "arms": summary,
        "both_vs_pads": paired(flags["both"] - flags["pads"], draws),
        "both_vs_damping": paired(flags["both"] - flags["damped"], draws),
        "interaction_pp": round(float(100 * difference.mean()), 3),
        "ci95_pp": np.percentile(100 * difference[draws].mean(axis=1), [2.5, 97.5])
        .round(3)
        .tolist(),
    }


def draw(data):
    p = Page(
        "Grip friction and load restraint",
        "The same 30 heavy, slippery cartons with four combinations of packing and grip. Each square is a matched seed.",
        540,
    )
    p.text(44, 46, "G1-WORLDBENCH   /   03     FOLLOW-UP", 18, GREEN, 700, mono=True)
    p.text(44, 107, "What if we change the hands and the packing?", 43, PAPER, 700)
    p.text(
        44,
        154,
        "Each column is one heavy, slippery carton. The robot uses the same controller in every row.",
        23,
        MUTED,
    )
    p.text(44, 213, "Intervention", 19, MUTED, 600)
    p.text(325, 213, "First carton", 19, MUTED)
    p.text(1096, 213, "Last carton", 19, MUTED, 400, "end")
    p.text(1184, 213, "Clean", 19, MUTED, 600, "middle")
    for i, m in enumerate(ARMS):
        y = 242 + i * 56
        r = data["arms"][m]
        p.text(
            44,
            y + 20,
            ["Original", "Restraint alone", "Grippier palms alone", "Both changes"][i],
            22,
            PAPER,
            600,
        )
        for j, s in enumerate(SEEDS):
            p.rect(325 + j * 26, y, 21, 25, GREEN if s in r["seeds"] else RULE, 3)
        p.text(
            1184,
            y + 20,
            f"{r['clean']} / 30",
            23,
            GREEN if r["clean"] else MUTED,
            700,
            "middle",
            True,
        )
    p.rect(44, 473, 18, 18, GREEN, 3)
    p.text(75, 490, "Clean transfer", 20, PAPER)
    p.rect(260, 473, 18, 18, RULE, 3)
    p.text(290, 490, "Missed at least one check", 20, PAPER)
    p.text(1235, 490, "30 fresh cases   /   120 simulations", 20, MUTED, 400, "end")
    p.save("mystery-packing")


if __name__ == "__main__":
    r = analyze()
    if "--write" in sys.argv:
        dump(OUT / "interaction.json", r)
        draw(r)
    else:
        assert r == json.loads((OUT / "interaction.json").read_text())
    print(r)

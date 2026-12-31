"""Verify the open distribution without access to private raw data or the GPU."""

from pathlib import Path
import csv, json
from core.record import sha
from collections import Counter
from scripts.pack_samples import SAMPLES
from core.audit import score
from core.leaderboard import GROUPS, PAIRS


def rows(name):
    with open(Path("results") / f"worldbench_{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def validate():
    for name, (_, expected) in SAMPLES.items():
        p = Path("showcase") / name
        audited = score(p)
        saved = json.loads((p / "results.json").read_text())
        assert audited["verified"] == expected == saved["verified"]
        assert saved["sha256"] == audited["sha256"]
        print(name, "pass" if expected else "expected failure", saved["sha256"][:12])
    trials = rows("trials")
    lookup = {(r["world"], r["mode"], int(r["seed"])): r for r in trials}
    expected = {
        (w, m, i)
        for w, modes in GROUPS.items()
        for m, count in modes.items()
        for i in range(100, 100 + count)
    }
    assert len(lookup) == len(trials) and set(lookup) == expected
    assert all(r["evidence"] == "rechecked" and len(r["sha256"]) == 64 for r in trials)
    summaries = rows("leaderboard")
    assert {(r["world"], r["mode"]) for r in summaries} == {
        (w, m) for w, m, _ in expected
    }
    for r in summaries:
        w, m = r["world"], r["mode"]
        group = [
            t for (world, mode, _), t in lookup.items() if world == w and mode == m
        ]
        success = sum(t["verified"] == "True" for t in group)
        assert success == int(r["verified"])
        assert len(group) == int(r["trials"]) == int(r["rechecked"])
        assert float(r["rate"]) == round(success / len(group), 4)
        if m == "astra_vision":
            assert int(r["accepted"]) == sum(t["reply"] == "accepted" for t in group)
    pairs = rows("paired")
    controls = rows("controls")
    expected = {(w, str(i)) for w, (_, n) in PAIRS.items() for i in range(100, 100 + n)}
    for data in [pairs, controls]:
        assert Counter((r["world"], r["seed"]) for r in data) == Counter(expected)
    for p in pairs:
        w, i = p["world"], p["seed"]
        base = next(c for c in controls if c["world"] == w and c["seed"] == i)
        live = lookup[w, "astra_vision", int(i)]
        assert live["state0"] == base["state0"]
        assert p["baseline"] == base["mode"] == PAIRS[w][0]
        assert (live["sha256"], base["sha256"]) == (
            p["supervised_sha256"],
            p["solo_sha256"],
        )
        assert (live["verified"], base["verified"]) == (p["supervised"], p["solo"])
        assert p["reply"] == live["reply"] == "accepted" or (
            p["reply"] == live["reply"] and not p["first_changed_command_s"]
        )
    logs = [
        json.loads(line)
        for line in Path("results/worldbench_reviews.jsonl").read_text().splitlines()
    ]
    events = {(r["study"], r["world"], r["seed"], r["review"]): r for r in logs}
    assert len(logs) == len(events) == 58
    for p in pairs:
        log = events["held", p["world"], int(p["seed"]), 0]
        t = lookup[p["world"], "astra_vision", int(p["seed"])]
        assert log["prompt_sha256"] == t["prompt_sha256"]
        assert log["reply"]["event"] == p["reply"]
        assert log["reply"].get("action", {}) == json.loads(p["action"])
    contact = rows("contact")
    assert len(contact) == 9
    for r in contact:
        for idx, name in enumerate(("prompt", "contact")):
            log = events["contact", r["world"], int(r["seed"]), idx]
            assert log["prompt_sha256"] == r[name + "_sha256"]
            assert log["reply"]["event"] == r[name + "_event"]
    for i, image in enumerate(("warehouse-review", "warehouse-contact")):
        assert (
            sha(Path("gallery", image + ".png"))
            == events["contact", "warehouse", 100, i]["prompt_sha256"]
        )
    print(
        f"{len(trials)} trial records and {len(pairs)} pairs agree with their published summaries."
    )


if __name__ == "__main__":
    validate()

"""Read private job progress without submitting, changing or exporting a job."""

import argparse
import json
from pathlib import Path

import huggingface_hub as hf

from scripts.round_job import available_credit


def show(name):
    api = hf.HfApi()
    root = Path(".cache/learning") / name
    j = json.loads((root / "job.json").read_text())
    info = api.dataset_info(j["repo"])
    assert info.private
    status = api.inspect_job(job_id=j["id"]).status.stage
    print(name, status, "account balance", api.get_credits().balance_usd)
    if status in ("COMPLETED", "ERROR", "CANCELED", "FAILED", "TIMEOUT"):
        try:
            print("conservative ceiling", available_credit(api))
        except RuntimeError:
            print("Other campaign job active")

    def read(file):
        path = j["prefix"] + "/" + file
        if not any(x.rfilename == path for x in info.siblings):
            return None
        return json.loads(
            Path(
                hf.hf_hub_download(
                    j["repo"], path, repo_type="dataset", revision=info.sha
                )
            ).read_text()
        )

    decision = read("selection.json")
    audit = read("scores.json")
    if decision:
        print("validation", decision)
    if not audit:
        return
    for group in [False, True]:
        for arm in ("map", "full", "half"):
            sub = [r for r in audit if (r["seed"] >= 100) == group and r["mode"] == arm]
            if not sub:
                continue
            print(
                "test" if group else "validation",
                arm,
                len(sub),
                "strict",
                sum(r["verified"] for r in sub),
                "clean",
                sum(
                    r["final_stable"]
                    and r["tray_placed"]
                    and not r["spills"]
                    and not r["collision_steps"]
                    for r in sub
                ),
                "opposed",
                sum(r["opposing_lift"] for r in sub),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    show(ap.parse_args().name)

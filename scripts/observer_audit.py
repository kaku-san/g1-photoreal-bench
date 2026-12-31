"""Rebuild exactly what the online agent saw, independent of any outcome."""

from zipfile import ZipFile
from pathlib import Path
import json
import hashlib
import cv2
import numpy as np
from core.leaderboard import PAIRS, rows, ROOT
from core.record import sha


def audit(folder):
    events = rows(folder / "decisions.jsonl")
    observations = rows(folder / "observations.jsonl")
    result = json.loads((folder / "results.json").read_text())
    assert result["hashes"]["decisions.jsonl"] == sha(folder / "decisions.jsonl")
    with ZipFile(folder / "observations.zip") as z:
        for idx, (request, reply) in enumerate(
            zip(events[::2], events[1::2], strict=True)
        ):
            assert request["event"] == "request" and request["id"] == reply["id"]
            obs = observations[request["step"] // 30]
            assert obs["step"] == request["step"]
            assert request["sensor_L_R_force_torque_touch"] == obs["sensors"][-18:]

            def load(cam):
                blob = z.read(f"{obs['step']:05}/{cam}.png")
                assert hashlib.sha256(blob).hexdigest() == obs["sha256"][cam]
                return cv2.imdecode(np.frombuffer(blob, np.uint8), 1)

            tile = np.vstack(
                (load("head"), np.hstack((load("left_wrist"), load("right_wrist"))))
            )
            source = folder / ("contact.png" if idx else "prompt.png")
            assert sha(source) == request["sha256"]
            assert np.array_equal(tile, cv2.imread(str(source)))
            row = dict(
                study=folder.parts[-3],
                world=result["world"],
                seed=result["seed"],
                review=idx,
                source_step=request["step"],
                prompt_sha256=request["sha256"],
                sensors=request["sensor_L_R_force_torque_touch"],
                allowed=request["allowed"],
                current=request.get("current", {}),
                request_wall_s=request["wall"],
                reply={
                    k: reply[k]
                    for k in ("event", "action", "latency_s", "step", "wall")
                    if k in reply
                },
                token_usage=None,
            )
            yield row


if __name__ == "__main__":
    events = []
    for w, (_, n) in PAIRS.items():
        for group, count in [("held", n), ("contact", 3)]:
            for seed in range(100, 100 + count):
                events.extend(audit(ROOT / w / group / "astra_vision" / str(seed)))
    assert len(events) == 58
    Path("results/worldbench_reviews.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in events)
    )
    print(len(events), "three-camera payloads matched sensor and image evidence")

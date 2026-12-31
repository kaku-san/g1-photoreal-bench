"""Export only the three policy files from the upstream checkout created by setup.sh."""

import hashlib
import subprocess
from pathlib import Path

REV = "0e9d1f9b61772905c9f7997b527f221dc7800fc9"
FILES = {
    "walker.onnx": "bdcbe1a754502d1a31f3d4cdcddfc95f9fe7ab3586f3ad08f154f3a2ce502fa8",
    "walker.onnx.data": "490486facd6b5429ba57b98e7ef586749019080fa94840303884046bd51b8271",
    "model_config.json": "32f6ab3da720f5d906a556c2317d442ef0df4de54d1424400fbcc1d2374ce9bf",
}


def fetch():
    cache = Path(".cache")
    cache.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        p = cache / name
        if p.exists():
            blob = p.read_bytes()
        else:
            blob = subprocess.check_output(
                ["git", "-C", "upstream", "show", REV + ":" + name]
            )
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f"Unexpected file digest for {p}")
        if not p.exists():
            p.write_bytes(blob)
        print("Verified", p)


if __name__ == "__main__":
    fetch()

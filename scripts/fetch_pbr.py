"""Fetch CC0 surface scans and indoor lighting from Poly Haven. No keys required."""

from pathlib import Path
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
import json, hashlib, argparse, time

root = Path(__file__).resolve().parents[1] / "assets" / "pbr"
names = {
    "oak": "oak_veneer_01",
    "concrete": "concrete_floor_02",
    "tile": "long_white_tiles",
    "steel": "metal_plate_02",
    "metal": "metal_plate",
    "kraft": "brown_leather",
    "studio": "photo_studio_loft_hall",
    "bay": "empty_warehouse_01",
}


def get(url):
    for i in range(3):
        try:
            return urlopen(
                Request(
                    url,
                    headers={
                        "User-Agent": "G1WorldBench/0.1 (github.com/kaku-san/g1-photoreal-bench)"
                    },
                ),
                timeout=45,
            ).read()
        except OSError:
            if i == 2:
                raise
            time.sleep(1 + i)


def fetch(pair):
    k, name = pair
    d = json.loads(get("https://api.polyhaven.com/files/" + name))
    rows = []
    for chan in ["Diffuse", "Rough", "nor_gl", "AO", "hdri"]:
        options = d.get(chan, {}).get(res, {})
        fmt = "hdr" if chan == "hdri" else "jpg"
        if fmt not in options:
            continue
        ref = options[fmt]
        path = root / (k + "_" + chan + "." + fmt)
        if not path.exists() or path.stat().st_size != ref.get("size"):
            blob = get(ref["url"])
            if ref.get("md5") and hashlib.md5(blob).hexdigest() != ref["md5"]:
                raise ValueError(ref["url"])
            path.write_bytes(blob)
        rows.append(
            dict(
                asset=name,
                file=path.name,
                source=ref["url"],
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    print(name, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--res", choices=("2k", "4k"), default="2k")
    res = p.parse_args().res
    root.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as pool:
        data = [r for block in pool.map(fetch, names.items()) for r in block]
    (root / "manifest.json").write_text(json.dumps(data, indent=2))

"""Fetch immutable café evidence from the private Hugging Face worker dataset.

Run from the project root with uv run --no-project --with huggingface_hub python
scripts/retrieve.py --watch. Each poll pins scores and ZIPs to the same commit.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")
os.environ["HF_HUB_VERBOSITY"] = "error"

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError

CACHE = Path(".cache")
HELD = Path("runs/worldbench/cafe/held")
MODES = {"force01": ("heuristic",), "pair02": ("oracle", "vision")}
SEEDS = {str(i) for i in range(100, 200)}


def download(repo, revision, name):
    return Path(
        hf_hub_download(
            repo,
            name,
            revision=revision,
            repo_type="dataset",
            local_dir=CACHE / "retrieve" / (revision if name.endswith(".json") else ""),
            token=True,
        )
    )


def scores(repo, revision, prefix):
    try:
        data = download(repo, revision, prefix + "/scores.json").read_bytes()
    except RemoteEntryNotFoundError:
        return {}
    rows = json.loads(data)
    for seed, row in rows.items():
        if (
            seed not in SEEDS
            or row["file"] != f"seed-{seed}.zip"
            or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
            or tuple(r["mode"] for r in row["runs"]) != MODES[prefix]
            or any(str(r["seed"]) != seed or r["world"] != "cafe" for r in row["runs"])
        ):
            raise ValueError("Invalid score row")
    dest = CACHE / (prefix + ".json")
    if not dest.exists() or dest.read_bytes() != data:
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
    return rows


def sync(repo):
    info = HfApi(token=True).dataset_info(repo)
    if not info.private or not info.sha:
        raise ValueError("Expected a private dataset and a commit hash")
    tables = {p: scores(repo, info.sha, p) for p in MODES}
    print(
        time.strftime("%T"),
        info.sha,
        "starts",
        {p: len(t) for p, t in tables.items()},
        flush=True,
    )
    return info.sha, tables


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evidence(mode):
    names = {"trajectories.npz", "meta.json"}
    if mode == "vision":
        names.update(("observations.jsonl", "observations.zip"))
    return names


def verify(folder, run):
    hashes = run["hashes"]
    if (
        set(hashes) != evidence(run["mode"])
        or hashes["trajectories.npz"] != run["sha256"]
        or json.loads((folder / "results.json").read_bytes()) != run
        or not (folder / "audit.csv").is_file()
        or any(sha(folder / name) != digest for name, digest in hashes.items())
    ):
        raise ValueError("Invalid evidence")
    meta = json.loads((folder / "meta.json").read_bytes())
    if any(meta[k] != run[k] for k in ("seed", "mode", "world")):
        raise ValueError("Mismatched metadata")


def retrieve(repo, revision, prefix, seed, row):
    runs = row["runs"]
    missing = []
    for run in runs:
        folder = HELD / run["mode"] / seed
        if folder.exists():
            verify(folder, run)
        else:
            missing.append(folder)
    if not missing:
        return
    path = download(repo, revision, prefix + "/" + row["file"])
    if sha(path) != row["sha256"]:
        path.unlink()
        raise ValueError("Archive checksum mismatch")
    # The worker emits flat files under one directory per condition and seed.
    # Build all destination names locally. Never pass remote paths to extractall.
    expected = {
        f"{mode}/{seed}/{name}"
        for mode in MODES[prefix]
        for name in evidence(mode) | {"results.json", "audit.csv"}
    }
    with tempfile.TemporaryDirectory(dir=CACHE) as staging:
        with zipfile.ZipFile(path) as z:
            if len(z.namelist()) != len(expected) or set(z.namelist()) != expected:
                raise ValueError("Unexpected archive layout")
            for name in expected:
                info = z.getinfo(name)
                if (
                    info.file_size > 256 * 1024**2
                    or info.compress_type != zipfile.ZIP_STORED
                ):
                    raise ValueError("Unexpected archive entry")
                target = Path(staging) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024**2)
        for run in runs:
            verify(Path(staging) / run["mode"] / seed, run)
        for folder in missing:
            (Path(staging) / folder.relative_to(HELD)).rename(folder)
    path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--prefix", choices=tuple(MODES))
    parser.add_argument("--seeds", nargs="+", help="Fetch just these seed numbers.")
    args = parser.parse_args()
    selected = set(args.seeds) if args.seeds else SEEDS
    if not selected <= SEEDS:
        parser.error("Specify seeds in 100..199")
    prefixes = (args.prefix,) if args.prefix else tuple(MODES)
    repo = HfApi(token=True).whoami()["name"] + "/g1-worldbench-runs"
    if not args.scores_only:
        for modes in MODES.values():
            for mode in modes:
                folder = HELD / mode
                if folder.resolve() != Path.cwd() / folder:
                    raise ValueError("Refusing to write through symlink")
                folder.mkdir(parents=True, exist_ok=True)
    pending = {}
    done = {}
    failures = {}
    sync_errors = 0
    with ThreadPoolExecutor(args.workers) as pool:
        while True:
            try:
                revision, tables = sync(repo)
                sync_errors = 0
            except (HfHubHTTPError, OSError) as exc:
                sync_errors += 1
                print("Sync failed", type(exc).__name__, flush=True)
                if not args.watch or sync_errors >= 5:
                    return 1
                time.sleep(10)
                continue
            if args.scores_only:
                return 0
            for prefix in prefixes:
                for seed, row in tables[prefix].items():
                    if seed not in selected:
                        continue
                    key = prefix, seed
                    digest = row["sha256"]
                    if key in done:
                        if done[key] != digest:
                            raise ValueError(f"Worker rewrote completed seed {key}")
                    elif key not in pending:
                        pending[key] = (
                            pool.submit(retrieve, repo, revision, prefix, seed, row),
                            digest,
                        )
            deadline = time.monotonic() + 25
            while True:
                for key, (future, digest) in list(pending.items()):
                    if not future.done():
                        continue
                    del pending[key]
                    exc = future.exception()
                    if exc is None:
                        done[key] = digest
                        print(time.strftime("%T"), "verified", *key, digest, flush=True)
                    else:
                        failures[key] = failures.get(key, 0) + 1
                        print(
                            "Failed",
                            *key,
                            type(exc).__name__,
                            failures[key],
                            flush=True,
                        )
                        if failures[key] >= 4:
                            return 1
                if not pending and (
                    not args.watch or len(done) == len(selected) * len(prefixes)
                ):
                    if not args.watch and args.seeds:
                        return int(len(done) != len(selected) * len(prefixes))
                    return int(bool(failures.keys() - done.keys()))
                if args.watch and time.monotonic() >= deadline:
                    break
                time.sleep(1)


if __name__ == "__main__":
    raise SystemExit(main())

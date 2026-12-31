# How to repeat G1-WorldBench

The published videos are replays. Scoring works without Blender, a camera, a paid service or a live supervisor. Run all commands from the root. Use Python 3.12 and keep assertions enabled. The pinned MuJoCo release is 3.3.2.

## 1. Inspect the five recordings

```sh
uv sync --frozen
.venv/bin/python -m scripts.verify_release
.venv/bin/python -m worlds.server_rack.check showcase/server_rack
```

The public samples include one pass per world, a collision and an unstable landing. The checker recomputes those verdicts and reconciles the rest of the public scorecards. It cannot recheck missing raw trials. Each sample contains the following files.

| File | What to inspect |
|---|---|
| `meta.json` | Seed, scene parameters, body and sensor indices, model and source metadata |
| `trajectories.npz` | 60 Hz poses, commands and sensors. Also 600 Hz watched-body states, externally applied wrenches and contact rows |
| `results.json`, `audit.csv` | Offline verdict, measures and SHA-256 hashes. A failed task can have intact evidence |
| `observations.zip`, `observations.jsonl` | Camera trials only. Three RGB PNGs and one 16-bit head depth PNG every 30 physics steps, calibration, telemetry and frame hashes |

A contact row holds the physics step, two geometry IDs, point in metres, normal, normal force and magnitude of tangential force in newtons. A compressed trajectory also records elapsed wall time. A rerun will therefore have a different file hash. Use hashes to check a specific file and use metrics to compare runs.

## 2. Test the controller and audit

```sh
./setup.sh
.venv/bin/python -m scripts.replay_pixels
CAFE_EVIDENCE=showcase/cafe WAREHOUSE_TRIAL=showcase/warehouse \
  .venv/bin/python -m unittest -v worlds.cafe.test_audit worlds.warehouse.tests.test_contract
.venv/bin/python audit.py
```

For the combined release check, run `scripts/check.sh` after setup with ffprobe installed. This also checks frame counts, playback rates and resolutions.

Setup retrieves the [pinned G1 and Dex3 model](https://github.com/luckyrobots/g1-manipulation-challenge/tree/0e9d1f9b61772905c9f7997b527f221dc7800fc9). The pixel replay supplies only camera observations and calibration to the arm controller. It opens the comparison trajectory after generating the entire control sequence. The v1 audit skips WorldBench folders. All 61 original archive entries were checked against the earlier table. The original commands and study live in [V1.md](V1.md).

## 3. Run a fresh simulation

```sh
.venv/bin/python -m worlds.base cafe vision --first 100
.venv/bin/python -m worlds.base server_rack bimanual --first 100
.venv/bin/python -m worlds.base warehouse tactile --first 100
.venv/bin/python -m core.audit runs/new/cafe/vision/100 runs/new/server_rack/bimanual/100 runs/new/warehouse/tactile/100
```

Choose a fresh `--output` directory each time. Headless Linux requires a working MuJoCo GL backend for camera modes. On macOS allow local graphics access. A warning about ARB_clip_control on the Mac indicates reduced depth precision. The recorded depth map uses units of 0.1 mm, which describes the encoding precision alone.

### Whole study

Use a separate working copy to keep original data intact. Every controller gets new dynamics. These commands create the **local**, unsupervised groups and matched controls. The main café set ran on Hugging Face, so graphics backends and numerical rounding can differ on a Mac.

```sh
py=.venv/bin/python
for mode in oracle vision heuristic; do
  "$py" -m worlds.base cafe "$mode" --first 100 --count 100 --output runs/repeat
done
for world in server_rack warehouse; do
  for mode in oracle heuristic; do
    "$py" -m worlds.base "$world" "$mode" --first 100 --count 10 --output runs/repeat
  done
done
"$py" -m worlds.base server_rack bimanual --first 100 --count 10 --output runs/repeat
"$py" -m scripts.paired_local
```

For the strict original archive layout, move the mode directories into `runs/worldbench/<world>/held/<mode>` in a new archive, except for `server_rack/bimanual`, which sits directly below the world. The paired script writes to `cafe/matched_1s/vision` and `warehouse/matched/tactile`. The rack pairs reuse its ordinary heuristic. Seeds 0–9 are café development examples. Seeds 100–199 are the frozen café starts. The supervisor gets 100–119 for café and 100–109 for each other world. Discovery and showcase runs are separate.

### Supplying an observer

A live trial requires a separate observer. This repository includes the file interface, with no embedded API credentials. We used a separate GPT-6.3 Astra agent. The observer read the three-view image and wrist and touch readings from the mailbox, then wrote a small JSON object. It had no access through that interface to mass, object coordinates, seeds, audit scores or future frames.

1. Start an observer in an empty mailbox. Run `WORLD_BENCH_MAIL=.cache/operator .venv/bin/python scripts/mail.py` to wait for the next request. Read the image named in the request inside the mailbox.
2. In a separate terminal run `.venv/bin/python -m scripts.live cafe --mail .cache/operator --count 20`. Repeat with `warehouse` and `server_rack`, each with count 10. Pass a fresh `--group` for new studies.
3. Return an answer with `WORLD_BENCH_MAIL=.cache/operator .venv/bin/python scripts/mail.py REQUEST_ID JSON_STRING` in the observer. Replace the last two arguments with the actual ID and a quoted JSON object containing only the requested controls. The response is written atomically. Each new ID identifies a new observation. An absent observer produces timeouts and local fallback. Never label those runs as model performance.

The initial request is at time zero. The loop checks replies every 50 ms of simulated time. Both the simulated clock and elapsed wall clock from camera startup must be inside the initial limit. The robot never waits for a decision. Rendering can slow the simulation below real time. The separate two-review pilot uses `scripts/contact_pilot.sh` and a second deadline relative to the new observation. See [the pilot](results/worldbench_contact.csv). [The observer audit](scripts/observer_audit.py) reconstructed all 58 three-camera images, matched them pixel for pixel with the submitted inputs, and matched all 18 sensor values per request to the observation logs. The mailbox records payload hashes, accepted settings, timings and timeout events. It does not provide provider token usage. A reply still absent when a review closes has no measured latency.

| World | Initial adjustment | Initial deadline | Extra pilot observation | Pilot reply budget |
|---|---|---:|---:|---:|
| Café | Carry duration and seating depth | 3.20 s | 1.75 s, seat only | 2.07 s |
| Rack | Push force limit offset | 2.63 s | 0.75 s | 1.88 s |
| Warehouse | Grip force offset | 4.60 s | 2.35 s | 3.25 s |

For the complete local archive run `.venv/bin/python -m core.leaderboard --fresh`, then `.venv/bin/python -m scripts.contact_results` for the optional pilot. Regenerate the public charts from CSV with `.venv/bin/python -m scripts.report`. The first command refuses incomplete archives. The project keeps the full raw archive locally and selected cloud evidence privately. Public sample checks and result summaries work independently.

### Optional Hugging Face jobs

The driver in [scripts/hf_batch.py](scripts/hf_batch.py) packages the simulation source and locally fetched model files. Check the upstream asset terms before uploading. It submits a paid job **only** with `--launch`, uses the logged-in account and checks that its destination dataset is private. The L4 worker ran oracle and vision together. A CPU worker ran the force heuristic. One setup attempt failed when the driver configuration directory was read-only. The corrected job writes its EGL configuration in a temporary directory. The observed total balance change across the three jobs was about $0.13. That figure is specific to this run.

## 4. Rebuild the videos

Use Blender 5.2 with Metal, FFmpeg and ffprobe. The graphics scripts use the saved trajectories in `showcase/` and `examples/cup`. They never call a policy. This stage needs no model credits.

```sh
.venv/bin/python -m scripts.pack_samples --restore
.venv/bin/python scripts/fetch_pbr.py
.venv/bin/python export.py coffee
./scripts/proofs.sh
for w in server_rack cafe warehouse legacy reel; do scripts/assemble.sh proof "$w"; done
# Optional full batch, 1920 × 1080, 30 fps, 32 samples per pixel
/usr/bin/caffeinate -i ./batch_overnight.sh
```

The 12 fps previews use 640 × 360 external and 320 × 180 inset sources in a 720p layout. The 32-sample stills use 1280 × 720. The 30-second film retimes the 3-second extracts for inspection. The full batch uses the entire recordings. For a clean rerender after changing the camera, move old frame directories aside. Existing frames otherwise resume in place. The source frame numbers refer to 60 Hz recorded poses, while the audit always covers all 600 Hz steps for the new worlds.

The studio uses Cycles with AgX, motion blur and denoising. The head and wrist replay lenses use an equisolid fisheye. The video compositor adds slight color dispersion and grain. It draws contact normal arrows with logarithmic lengths and illustrative wire outlines. This camera treatment is separate from the pinhole images used for control. [Poly Haven](https://polyhaven.com/license) supplies CC0 materials and interior lighting. The [manifest](results/pbr-manifest.json) records URLs, hashes and the 2K maps used here. The box surface uses a tinted texture as a kraft approximation. The fetcher also supports `--res 4k`.

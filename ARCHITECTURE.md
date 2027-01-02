# Repository Architecture · G1-WorldBench

This repository is organized as a reproducible, contact-audited humanoid simulation and photoreal replay suite. Every published claim links directly to SHA-256 verified CSV/JSON scorecards and offline audit scripts.

---

## Directory Map

```text
g1-photoreal-bench/
├── README.md                 # Executive overview, headline results, and quickstart
├── ARCHITECTURE.md           # This repository map
├── REPRODUCE.md              # Step-by-step commands to verify & re-run studies
├── LAUNCH_THREAD.md          # Sourced launch thread draft with exact metric citations
├── V1.md                     # Archived v1 standing-G1 café study (commit feabc22)
│
├── core/                     # Shared simulation engine, vision, stress randomizer & 600 Hz audit
│   ├── robot.py              # Unitree G1 + Dex3 assembly, sensors, actuator limits
│   ├── vision.py             # Calibrated RGB-D head & wrist camera renderer
│   ├── record.py             # Deterministic 600 Hz physics -> 60 Hz .npz + contact recorder
│   ├── audit.py              # Independent offline contact, force, spill, and stability verifier
│   ├── limits.py             # URDF joint-velocity audit
│   ├── stress.py             # 100-trial adversarial domain randomizer
│   └── leaderboard.py        # Scorecard reconciliation across all worlds
│
├── worlds/                   # Self-contained physics environments, auditors & Blender stages
│   ├── base.py               # Unified CLI runner (`python -m worlds.base <world> <mode>`)
│   ├── cross_load/           # Flagship 4-humanoid CBWBT loaded carry + causal contact study
│   │   ├── scene.py          # 4 humanoids (18.7–67.0 kg) + free carton + +/-70 mm rail
│   │   ├── residual.py       # Frozen v1 inverse-dynamics feedback patch (+5,600 B)
│   │   ├── residual_v2.py    # Frozen v2 shock-reflex controller (+6,868 B)
│   │   ├── neural.py         # TCN early-warning runtime wrapper
│   │   ├── stop.py           # Exact bounded +/-70 mm inelastic end-stop referee
│   │   ├── causal.py         # Controlled v_crit sweep + 4-way contact-model causal panel
│   │   └── audit.py          # 200 Hz zero-gap palm & foot-contact referee
│   ├── cafe/                 # Bimanual moving-counter glass & 28-bean stress world
│   ├── server_rack/          # 18-link flex cable + sub-2 mm connector insertion & pull test
│   ├── warehouse/            # Free-base standing G1 + rolling trolley + hidden-CoM carton
│   ├── mystery/              # 6,300-trial sliding-load & packing study
│   ├── kirana/               # Exploratory multi-G1 grocery store studies
│   └── blackout/             # Exploratory mechanical pipe-signaling study
│
├── policies/                 # Pluggable control & perception policies
│   ├── vision_pose.py        # Zero-oracle RGB-D rim tracker
│   ├── heuristic_v2.py       # Force- & slip-reactive local controllers
│   ├── wbc_balance.py        # Free-base standing balance controller
│   ├── astra_vision.py       # Live mailbox interface for vision-language supervision
│   └── contact_review.py     # Mid-contact review protocol
│
├── studio/                   # Offline Blender 5.2 Metal Cycles photoreal rendering & compositing
│   ├── render.py             # Universal PBR Cycles renderer (AgX, motion blur, fisheye)
│   ├── materials.py          # Poly Haven CC0 PBR texture loader & robot shaders
│   ├── wireframe.py          # Argon-style wireframe + 3D contact-force arrow pass
│   ├── cross_render.py       # Four-humanoid lineup & matched comparison Cycles renderer
│   └── compose.py            # 1080p multi-camera HUD & flagship reel compositor
│
├── scripts/                  # Verification, cloud fine-tuning (HF Jobs) & chart generators
│   ├── verify_release.py     # Offline check of 390 WorldBench trials & 5 showcase replays
│   ├── verify_learning.py    # Offline check of cross_load v2/TCN & Café ACT CSVs/hashes
│   ├── replay_pixels.py      # Regenerates Café vision commands purely from saved pixels
│   ├── showcase.py           # Rebuilds docs/index.html JSON fixture from audited CSVs
│   ├── hf_batch.py           # Private Hugging Face GPU job launcher (EGL/CPU)
│   ├── hf_train_cross_net.py # Private L4 TCN early-warning trainer
│   └── hf_train_cafe_vla.py  # Private L4/A10G LeRobot ACT trainer
│
├── results/                  # Audited CSV scorecards, JSON summaries & SHA-256 manifests
│   ├── cross_load/           # v0/v1/v2/TCN scorecards + causal/ contact-physics study
│   ├── refinement/           # Rounds 2–4 fine-tuning log (carry-r2, cafe-r2/r3/r4) + SHA256SUMS
│   ├── mystery/              # 6,300-trial mystery-box study
│   └── kirana/, blackout/, fragile_probe/  # Exploratory side studies
│
├── showcase/                 # Public downloadable .npz trajectories for offline re-audit
├── gallery/                  # Published 1080p Metal Cycles videos, stills & SVG charts
└── docs/                     # Self-contained GitHub Pages interactive showcase (index.html + media/)
```

---

## Why Legacy v1 Shims Remain at Root

Thin wrapper files at the repository root (`scene.py`, `policy.py`, `record.py`, `audit.py`, `render.py`, `compose.py`, `heuristic*.py`, `*.sh`, `*.command`) and `examples/` + `heuristic-results/` are intentionally kept in place so that:
1. All published commands in [V1.md](V1.md) and commit `feabc22` continue to run unmodified.
2. All frozen SHA-256 manifests (`results/cross_load/v2/freeze.json`, `results/refinement/SHA256SUMS`, `scripts/verify_learning.py`, `scripts/verify_release.py`) verify cleanly on a fresh checkout.

---

## Verification Entrypoints

Run these offline checks from the repository root to validate every published table and hash:

```bash
# 1. Verify cross-embodiment v0/v1/v2/TCN & Café ACT Round 1 tables + hashes
python3 -m scripts.verify_learning

# 2. Verify Rounds 2–4 fine-tuning log & scripts (carry-r2, cafe-r2/r3/r4)
shasum -a 256 -c results/refinement/SHA256SUMS

# 3. Verify 390 WorldBench trials, 40 Astra pairs, and 5 showcase trajectories (requires .venv)
.venv/bin/python -m scripts.verify_release

# 4. Re-run the 4-humanoid causal contact-physics study (requires scripts/cross_setup.sh)
.cache/cross-env/bin/python -m worlds.cross_load.causal

# 5. Rebuild the interactive GitHub Pages showcase from audited CSVs
.cache/cross-env/bin/python -m scripts.showcase
```

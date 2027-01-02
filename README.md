# G1-WorldBench

**Contact-audited, photoreal humanoid manipulation benchmarks in MuJoCo + Blender 5.2 Metal Cycles.**

> **Core finding across 7,500+ audited simulations:** Watching 30 fps replays hides 1.7–5.0 ms contact losses—and **physical contact modeling & approach geometry dominate neural fine-tuning and online VLM supervision** across four distinct humanoids (18.7–67.0 kg).

[**Interactive Showcase (docs/index.html)**](docs/index.html) · [**Repository Map**](ARCHITECTURE.md) · [**Reproduce**](REPRODUCE.md) · [**Launch Thread**](LAUNCH_THREAD.md) · [**All Scorecards**](results)

### Headline Summary

| Study | Scale | Key Finding | Report & Data |
|---|---:|---|---|
| **1. Cross-Embodiment Loaded Carry** *(4 humanoids, 19–67 kg)* | 800+ trials | Stock 94 KB CBWBT passes 40/40 empty and drops 80/80 loaded. A 6.9 KB physics-residual reflex (`v2`) hits **24/80** strict (7/20 unseen T1). Two GPU-trained TCN warning rounds lift F1 `0.184 → 0.452` yet score **0/40** on hard-stop sliding loads. | [v1](results/cross_load) · [v2 & TCN](results/cross_load/v2) · [Round 2](results/refinement) |
| **2. Causal Contact-Physics Study** *(Frozen `v2`, 4 humanoids)* | 160 trials + `v_crit` | Every robot hits a **60–80 mm/s** physical ceiling under rigid end-stops. Swapping *only* internal carton contact (`foam_bumper` or `μ=0.30` dry friction) jumps the exact same frozen `v2` from **0/40 → 21–22/40** strict (**6–7/10** unseen T1). | [Causal study](results/cross_load/causal) · [Chart](gallery/cross-load-causal.svg) |
| **3. Three Photoreal Worlds + Café ACT Rounds 1–4** | 390 + 400 trials | Server-rack 18-link flex cable, Café 28-bean moving tray, Free-base Warehouse. Raw RGB ACT scores **0/100**; switching to an **overhead map** hits **92 clean / 87 strict** vs **93 clean / 86 strict** (+ACT; 85 averaged). Live Astra supervision stays flat at **30/40** (9/9 mid-contact timeouts). | [Café ACT](results/CAFE_ACT.md) · [Rounds 2–4](results/refinement) · [Leaderboard](results/worldbench_leaderboard.csv) |
| **4. Mystery Sliding-Load Box** *(Standing G1)* | 6,300 trials | A short test lift beats weight-adjusted grip (`532` vs `528` per 1,000). On the hardest heavy, slippery boxes, restraining internal cargo jumps strict passes from **0/30 → 28/30**. | [Mystery study](results/mystery) · [Replay](gallery/mystery.mp4) |

---

## 1. Cross-Embodiment Loaded · Can four humanoids keep hold of a shifting load?

[![Booster K1, Unitree G1, Booster T1 and Unitree H1-2 carrying free cartons in four recorded simulations](gallery/cross-load-lineup.png)](gallery/cross-load.mp4)

[**Watch both shots in 1080p**](gallery/cross-load.mp4) · [Four-robot lineup](gallery/cross-load-lineup.mp4) · [Stock vs v1](gallery/cross-load-compare.mp4) · [Inspect the 5 ms gap](gallery/cross-load-gap.png) · [Interactive showcase](docs/index.html)

**All four kept their cartons. All four failed this trial.** On seed 300, each lost opposing palm force for at least one 5 ms physics step. A 30 fps film hides that gap.

In the original experiment, a 5,600-byte inverse-dynamics feedback patch (`v1`) took the CPU-only [CBWBT](https://github.com/fxxie2/cbwbt_blog) controller from **0 to 19 strict passes in 80 matched loaded starts** with a bounded ±70 mm rail, avoiding drops in **58 of 80** trials (and **0/20 drops** on the held-out unseen **Booster T1**).

[![Same H1-2, seed 306 and sliding payload. The stock tracker dropped it and the patched controller completed the turn.](gallery/cross-load-compare.png)](gallery/cross-load-compare.mp4)

This was the **only** strict sliding pass with the bounded rail—the internal weight stopped at 57.4 mm, short of the end stop. Replacing MuJoCo’s soft joint limits (which let the weight travel to 86.08 mm) with an enforced ±70 mm rail dropped sliding strict passes from **15/40 to 1/40** while keeping no-drop carries identical at 28/40.

[**v1 report**](results/cross_load) · [Matched chart](gallery/cross-load-bounded.svg) · [Wireframe contact proof](gallery/cross-load-wire.png) · [Frozen v1 patch](worlds/cross_load/residual.py) · [Film checksums](results/cross_load/films.sha256)

### Does a learned early warning improve the carry?

[![Strict passes on 80 new loaded starts](gallery/cross-load-four-way.png)](results/cross_load/v2)

The CPU-only **v2 shock reflex** (`+6,868 B`, `100,656 B` total) rose to **24/80** strict on fresh starts `600–609` (**7/20** on unseen T1)—all 24 on rigid cartons. Adding an L4-trained 17K-parameter TCN early-warning network dropped strict passes to **21/80**. In **Round 2**, trimming training windows strictly before the first gap raised validation F1 from **0.184 to 0.452**, yet strict passes on 80 new starts (`900–909`) stayed flat (**16/80** vs **16/80** for v2 alone) and **0/40 on sliding loads**.

[v2 & TCN report](results/cross_load/v2) · [Round 2 fine-tuning log](results/refinement) · [Original CSV](results/cross_load/neural_paired.csv) · [Fresh 600 CSV](results/cross_load/v2/fresh.csv) · [Fresh 900 CSV](results/refinement/carry-r2.csv)

---

## 2. Causal Contact-Physics Study · Why every controller scored 0/40 on hard-stop sliding

[![Same frozen v2 controller under four contact models on 40 matched sliding starts](gallery/cross-load-causal.svg)](results/cross_load/causal)

Holding the **frozen `v2` controller (`100,656 B`) 100% byte-identical**, we tested the failure mechanism causally across all four humanoids (`booster_k1`, `unitree_g1`, unseen `booster_t1`, `unitree_h1_2`):

1. **Controlled static-hold impulse ceiling ($v_{\text{crit}}$):** Under standard 10 ms contact stiffness, **every robot from 18.7 kg to 67.0 kg hits a 60–80 mm/s physical ceiling** where a single instantaneous rigid-wall impact forces a 5 ms `0.0 N` trailing-palm unload—even on a stationary robot squeezing at steady preload.
2. **Matched 40-start sliding panel (`seeds 600–609`):**

| Contact model (Frozen `v2` · zero controller changes) | Strict /40 | No drop /40 | Unseen T1 /10 | K1 /10 | G1 /10 | H1-2 /10 |
|---|---:|---:|---:|---:|---:|---:|
| `hard_ice` *(0 rail friction, instantaneous ±70 mm wall)* | **0** | 30 | 0 | 0 | 0 | 0 |
| `soft_palms` *(25 ms palm elastomer, 0 friction, hard wall)* | **1** | 28 | 0 | 1 | 0 | 0 |
| `foam_bumper` *(0 friction, 35 ms compliant cardboard stop)* | **21** | 29 | **6** | 4 | 4 | 7 |
| `cardboard_friction` *(dry internal friction $\mu=0.30$, hard wall)* | **22** | 28 | **7** | 4 | 5 | 6 |

[**Full causal report & `v_crit` table**](results/cross_load/causal) · [Runner (`worlds/cross_load/causal.py`)](worlds/cross_load/causal.py) · [Panel CSV](results/cross_load/causal/panel_600.csv)

---

## 3. Three Photoreal Worlds & Café ACT Rounds 1–4

[![Two Dex3 fingers pressing a power connector into a simulated rack. Open the 30-second 1080p film.](gallery/server-rack.png)](gallery/worldbench-flagship-1080p.mp4)

[**Watch the 30-second flagship reel · 1080p at 30 fps**](gallery/worldbench-flagship-1080p.mp4) · [1080p Cup](gallery/cup2-1080p.mp4) · [1080p Bottle](gallery/bottle2-1080p.mp4) · [Five downloadable recordings](showcase) · [Original v1 study](V1.md)

| Full replay · 1080p at 30 fps | Task | What the 600 Hz audit verified |
|---|---|---|
| [Server rack · 4 s](gallery/server-rack-1080p.mp4) | Push a loose power connector into a rack while guiding an 18-link flexible cable with the left hand. | [15.55 mm min engagement](showcase/server_rack/results.json) under a 2 N pull for 0.5 s; 10.85 N peak contact force. |
| [Café · 5.6 s](gallery/cafe-v2-1080p.mp4) | Track a moving glass of 28 beans, slide a tray into place with the left hand, and release without spilling. | [94 mm lift](showcase/cafe/results.json), 28/28 beans retained, zero unsupported interval. |
| [Warehouse · 7.3 s](gallery/warehouse-1080p.mp4) | Free-base G1 squeezes a 3.89 kg carton between palms, pivots, and unloads a wheeled trolley without stepping. | [170 mm lift](showcase/warehouse/results.json), 22 mm minimum center-of-mass margin. |

Smaller 12 fps previews · [Film](gallery/worldbench-flagship.mp4) · [Server rack](gallery/server-rack.mp4) · [Café](gallery/cafe-v2.mp4) · [Warehouse](gallery/warehouse.mp4)

| [Café](worlds/cafe) | [Warehouse](worlds/warehouse) |
|---|---|
| [![Glass and tray](gallery/cafe-v2.png)](gallery/cafe-v2-1080p.mp4) | [![G1 standing on both feet beside a trolley](gallery/warehouse.png)](gallery/warehouse-1080p.mp4) |

### Café ACT Fine-Tuning (Rounds 1–4 · 100 identical starts, seeds 100–199)

| Round / Controller | Opposing lift | Clutter hits | Clean | Strict |
|---|---:|---:|---:|---:|
| Round 1 · Standalone RGB ACT (80 demos) | 7 | — | 0 | 0 |
| Baseline · Vision heuristic (marked rim) | 100 | 25 | 75 | 75 |
| Baseline · Reactive oracle (exact rim) | 100 | 9 | 91 | 84 |
| Round 2 · Lower quadratic map / **+ ACT** | 100 / 100 | 25 / 26 | 75 / 74 | 75 / 74 |
| Round 3 · **Overhead map** / **+ ACT** | 100 / 100 | 8 / 7 | 92 / **93** | **87** / 86 |
| Round 4 · Overhead map + **temporal avg ACT** | 100 | 7 | **93** | 85 |

Approach geometry cut clutter hits from **25 → 8** and lifted strict passes from **75 → 87/100**. Adding ACT rescued 3 clutter failures (reaching **93/100** clean landings) but introduced 4–5 millisecond support gaps (`86` and `85` strict). [**Read the full 4-round fine-tuning log**](results/refinement) · [Round 1 ACT trace](results/CAFE_ACT.md).

### Live GPT-6.3 Astra Supervision (40 paired starts)

**The total stayed at 30/40 with or without live Astra supervision** (Café 17/20 vs 17/20, Rack 10/10 vs 10/10 because all 10 replies missed the 2.63 s deadline, Warehouse 3/10 vs 3/10). In a second mid-contact pilot, **all 9/9 replies missed their deadlines** (median reply times 2.40–3.29 s on a busy Mac). [Paired CSV](results/worldbench_paired.csv) · [Review logs](results/worldbench_reviews.jsonl) · [Supervision chart](gallery/supervision.svg).

---

## 4. Mystery Sliding-Load Box · 6,300 trials

[![Mystery carton transfer](gallery/mystery.png)](results/mystery)

Identical cartons conceal different weights, surface friction, and internal shifting cargo. A short test lift raised clean transfers from **449 to 532 per 1,000**; adjusting grip from the weight estimate yielded **528**. On 30 heavy, slippery cartons, grippier hands alone landed 30/30 yet lost support on every run; restraining internal cargo as well yielded **28/30 strict passes**.

[**Read the study & charts**](results/mystery) · [Paired replay](gallery/mystery.mp4) · [Public recordings](showcase/mystery) · [All 6,300 trials](results/mystery/trials.csv)

---

## Quick Verification & GitHub Pages

```sh
git clone https://github.com/kaku-san/g1-photoreal-bench.git
cd g1-photoreal-bench

# Offline verification of all published learning tables & SHA-256 checksums (no GPU required)
python3 -m scripts.verify_learning
shasum -a 256 -c results/refinement/SHA256SUMS

# Full MuJoCo setup + WorldBench release check + Causal contact study
./setup.sh
.venv/bin/python -m scripts.verify_release
./scripts/cross_setup.sh
.cache/cross-env/bin/python -m worlds.cross_load.causal
```

**Live interactive showcase:** Open [docs/index.html](docs/index.html) locally, or enable **GitHub Pages → Source: `main` / `/docs`** in repository settings to publish it live at `https://kaku-san.github.io/g1-photoreal-bench/`. See [ARCHITECTURE.md](ARCHITECTURE.md) and [REPRODUCE.md](REPRODUCE.md) for full details.

---

## Exploratory Side Studies

Additional exploratory benchmarks built during development remain fully reproducible and archived here:

| Study | Summary | Links |
|---|---|---|
| **Nukkad Kirana · Multi-G1 Shop** | Five free-base Unitree G1s walking, picking packets, packing thailas, and serving counters in one MuJoCo store (plus playable offline simulator). | [Shelf live viewer](results/kirana/shelf) · [Thaila packing](results/kirana/thaila) · [Service handoffs](results/kirana/service) · [Walking audit](results/kirana/walk) · [Standing G1 Cycles](results/kirana/g1) · [Grid sim](results/kirana) |
| **Blackout Pipe Signaling** | Mechanical vibration signaling through a branched pipe during a communications blackout under a damage constraint. | [Blackout study](results/blackout) · [15 s replay](gallery/blackout.mp4) |
| **Fragile Cargo Probe** | Paired diagnostic probing amplitudes to detect loose cargo without disturbing it. | [Fragile probe study](results/fragile_probe) |

---

## Credits

Built with [MuJoCo](https://github.com/google-deepmind/mujoco), [CBWBT](https://github.com/fxxie2/cbwbt_blog), [GMR](https://github.com/YanjieZe/GMR), [Lucky Robots G1 + Dex3](https://github.com/luckyrobots/g1-manipulation-challenge), [Unitree Open Source](https://www.unitree.com/opensource), [Booster Assets](https://github.com/BoosterRobotics/booster_assets), [LeRobot](https://github.com/huggingface/lerobot), [Blender](https://www.blender.org/), [Poly Haven CC0](https://polyhaven.com/license), [FFmpeg](https://ffmpeg.org/), and [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs). Inspired by [Argon Robotics](https://argonrobotics.ai/simreal), [Kratik Lodha](https://x.com/kratikl_/status/2132503533442482439), [Frank Dou](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/main/PlayGround_Reconstruction), and [Jiayi Weng](https://github.com/Trinkle23897/beating-neural-nets/tree/main/unitree). Builds on [robot-manipulation-bench](https://github.com/kaku-san/robot-manipulation-bench).

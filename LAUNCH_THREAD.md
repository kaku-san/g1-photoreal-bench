# G1-WorldBench · Launch Thread Draft for X

Post each numbered entry as a reply to the previous one. Every figure below is backed by SHA-256 verified CSVs and JSON summaries in the repo.

1/ I watched four simulated humanoids (18.7 kg to 67.0 kg) turn 90° with a free carton between their hands. None dropped it. Watching the 30 fps video, I thought all four had passed.

Then I checked palm force at 200 Hz. All four failed.

2/ At 30 fps, the camera captures one frame every 33 ms. MuJoCo checks both palms every 5 ms.

At 2.550 s, the Booster K1’s left palm dropped from 16.1 N to 0.0 N. Five milliseconds later it spiked to 25.4 N. The video completely hides it.

3/ I started from CBWBT—a 94 KB, zero-neural-net MuJoCo iLQR controller that generalizes across humanoids—and added a free-joint carton with a ±70 mm internal sliding weight. Zero welds. Zero gravcomp.

The stock 94 KB controller passed 100% empty-handed and dropped all 80 loaded starts.

4/ A 5,600-byte inverse-dynamics feedback patch (v1) cut drops from 80/80 to 22/80—and 0/20 drops on a strictly held-out unseen Booster T1.

This clip shows the same Unitree H1-2 on seed 306 with and without it. It was v1’s ONLY strict sliding pass in 40 tries—because the weight stopped at 57.4 mm, short of the end wall.

5/ I nearly reported 15/40 sliding passes. MuJoCo’s soft joint limit let the internal weight travel to 86.08 mm instead of 70 mm.

Enforcing a hard ±70 mm end-stop dropped strict passes from 15/40 to 1/40—even though 28/40 still never dropped the carton. Same controller. Different stop physics.

6/ Next I built a 6.9 KB shock-reflex controller (v2) and trained TWO rounds of L4-GPU temporal convolutional networks to predict grip loss 50 ms early.

On 80 fresh starts (600–609):
- Stock CBWBT: 0/80
- Grip feedback (v1): 19/80
- Shock reflex (v2): 24/80 (7/20 unseen T1)
- v2 + TCN (R1): 21/80

Round 2 pre-loss training lifted TCN validation F1 from 0.184 → 0.452, yet strict passes on fresh seeds 900–909 stayed flat (16/80 vs 16/80) and **0/40 on sliding loads**.

7/ So WHY did every controller—hand-written and GPU-trained—score 0/40 on hard-stop sliding cartons?

I ran a controlled causal sweep across all 4 humanoids holding frozen v2 byte-identical. Under 10 ms contact stiffness, every robot (19–67 kg) hits a **60–80 mm/s** physical ceiling where a rigid wall slam forces a 5 ms zero-normal unload—even while stationary.

8/ Swapping ONLY the contact physics inside the box—zero bytes of controller code changed—on those exact same 40 sliding starts:
- Hard instantaneous wall, 0 friction: **0/40** (T1: 0/10)
- Softer outer palms (25 ms): **1/40** (T1: 0/10)
- Compliant 35 ms cardboard end-stop: **21/40** (T1: 6/10)
- Dry internal cardboard friction (μ=0.30, hard wall): **22/40** (T1: 7/10)

Contact-model assumptions moved strict passes by +22/40. Two rounds of neural early-warning training moved them by 0.

9/ The same pattern showed up in two other studies we ran on Unitree G1:
- **6,300 mystery-box trials:** Restraining loose cargo beat software weight estimation (`0/30 → 28/30` on heavy slippery boxes).
- **4 rounds of Café ACT fine-tuning (100 matched starts):** Raw RGB ACT scored `0/100`. Switching to a camera-aligned overhead approach jumped strict passes from `75 → 87/100` (map) vs `93 clean / 86 strict` (+ACT; `85` with temporal averaging).

10/ Takeaway: before training a bigger policy on simulation benchmarks, audit contact at full physics rate and vary your contact solver.

Interactive 200 Hz force traces, 1080p Metal Cycles replays, and every SHA-256 audited scorecard are open-source:
https://github.com/kaku-san/g1-photoreal-bench

Credit to the CBWBT & GMR teams. Sharing with @www1162506 @xie_fengze32905 @Trinkle23897

## Attachments

| Post | Asset |
|---|---|
| 1 | [Four independent carries (1080p)](gallery/cross-load-lineup.mp4) |
| 2 | [First 5 ms palm-force gap](gallery/cross-load-gap.png) |
| 4 | [Matched H1-2 pair (1080p)](gallery/cross-load-compare.mp4) |
| 5 | [Wireframe contact-force proof](gallery/cross-load-wire.png) |
| 6 | [Four-controller comparison](gallery/cross-load-four-way.png) |
| 8 | [Causal contact-model chart](gallery/cross-load-causal.svg) |
| 9 | [Mystery carton paired replay](gallery/mystery.mp4) |

## Verification Sources

- Cross-load v1/v2 & TCN R1: [results/cross_load/summary.json](results/cross_load/summary.json) · [results/cross_load/v2/summary.json](results/cross_load/v2/summary.json)
- Round 2 Pre-loss TCN & Café ACT Rounds 2–4: [results/refinement/README.md](results/refinement/README.md) · [results/refinement/SHA256SUMS](results/refinement/SHA256SUMS)
- Causal contact-physics study ($v_{\text{crit}}$ & 40-start panel): [results/cross_load/causal/README.md](results/cross_load/causal/README.md) · [results/cross_load/causal/summary.json](results/cross_load/causal/summary.json)
- Mystery box (6,300 trials): [results/mystery/README.md](results/mystery/README.md)
- Interactive showcase: [docs/index.html](docs/index.html) (enable GitHub Pages on `main / docs` for live URL)

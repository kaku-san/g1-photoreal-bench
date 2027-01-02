# Causal Contact-Physics Study · Why every controller scored 0/40 on hard-stop sliding cartons

In the [bounded-rail follow-up](../v2), both the hand-written `v2` shock reflex (`100,656 B`) and two GPU-trained temporal convolutional networks (`v2 + TCN` Round 1 and Round 2) scored **0/40 strict zero-gap passes** on sliding-load cartons—even while preventing drops in 28–30/40 starts. Twenty-seven of the 40 first gaps occurred one 5 ms tick after an internal end-stop impact, which established association but not causation.

This study holds the **exact frozen `v2` controller (`source_sha256: d8b57ac4...`) 100% byte-identical** and tests the mechanism causally across all four humanoids (`booster_k1`, `unitree_g1`, unseen `booster_t1`, and `unitree_h1_2`).

![Same controller, different contact physics on 40 matched sliding starts](../../../gallery/cross-load-causal.svg)

## 1. Controlled static-hold impulse ceiling ($v_{\text{crit}}$)

Each robot holds a stationary 5%-mass sliding carton at steady palm preload for 45 ticks (225 ms). We then place the internal ballast 0.2 mm from the +70 mm wall at controlled approach speed $v \in [20, 600]\text{ mm/s}$ and step through the frozen `EndStop` impact referee for 6 ticks.

| Robot | Body mass | Preload (10 ms) | $v_{\text{crit}}$ (`solref` 10 ms) | $v_{\text{crit}}$ (`solref` 25 ms) | $v_{\text{crit}}$ (`solref` 40 ms) |
|---|---:|---:|---:|---:|---:|
| Booster K1 | 18.7 kg | 21.44 N | **80 mm/s** | 60 mm/s | 80 mm/s |
| Unitree G1 | 34.4 kg | 45.64 N | **80 mm/s** | 120 mm/s | 140 mm/s |
| Booster T1 *(unseen)* | 35.2 kg | 44.75 N | **60 mm/s** | 60 mm/s | 80 mm/s |
| Unitree H1-2 | 67.0 kg | 73.53 N | **80 mm/s** | 140 mm/s | 180 mm/s |

**Causal finding:** At the benchmark’s standard contact time constant (`solref = 10 ms`), **every robot from 18.7 kg to 67.0 kg hits a 60–80 mm/s physical ceiling** where a single instantaneous rigid-wall impact causes the trailing palm’s unilateral normal force to drop to `0.0 N` for one 5 ms tick—even on a stationary robot squeezing near motor torque limits. No software early warning can prevent a 5 ms unload once a frictionless internal mass slams a rigid wall faster than $v_{\text{crit}}$.

## 2. Matched 40-start sliding panel (seeds 600–609)

Using the exact same 40 sliding starts (`seeds 600–609 × 4 robots`) and the **exact same frozen `v2` controller**, we compare four contact-physics conditions:

| Contact model | Strict /40 | No drop /40 | Unseen T1 /10 | K1 /10 | G1 /10 | H1-2 /10 |
|---|---:|---:|---:|---:|---:|---:|
| `hard_ice` *(0 internal friction, instantaneous ±70 mm wall — v2 baseline)* | **0** | 30 | 0 | 0 | 0 | 0 |
| `soft_palms` *(25 ms palm elastomer, 0 internal friction, instantaneous wall)* | **1** | 28 | 0 | 1 | 0 | 0 |
| `foam_bumper` *(0 internal friction, 35 ms compliant cardboard end-stop)* | **21** | 29 | **6** | 4 | 4 | 7 |
| `cardboard_friction` *(dry internal friction $\mu_{\text{in}}=0.30$, hard ±70 mm wall)* | **22** | 28 | **7** | 4 | 5 | 6 |

**Takeaway:**
- Softening only the outer palms (`soft_palms`) barely helps (**1/40**, `0/10` on T1) because high-speed frictionless wall slams still exceed $v_{\text{crit}}$ while softer palms weaken rigid support.
- Replacing the zero-duration rigid anvil with a realistic **35 ms compliant cardboard end-stop** (`foam_bumper`, still zero internal friction) jumps strict passes from **0/40 → 21/40** (**6/10** zero-shot on unseen T1) with almost identical no-drop count (`29` vs `30`).
- Adding realistic **dry internal sliding friction** ($\mu_{\text{in}}=0.30$, still keeping the hard ±70 mm `EndStop`) jumps strict passes from **0/40 → 22/40** (**7/10** zero-shot on unseen T1), while the ballast still slides freely inside the carton (up to 37.6 mm on H1-2).

Contact-model assumptions inside the carton change the headline strict score by **+21 to +22 passes out of 40** for the *exact same frozen controller*—far more than adding a GPU-trained neural early-warning network (`0` sliding passes gained across two rounds).

## Reproduce

```bash
.cache/cross-env/bin/python -m worlds.cross_load.causal
```

Data and hashes: [vcrit.csv](vcrit.csv) · [panel_600.csv](panel_600.csv) · [summary.json](summary.json) · [Runner](../../../worlds/cross_load/causal.py)

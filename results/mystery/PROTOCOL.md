# Before the test · G1 mystery cartons

**Question.** Can load feedback improve two-handed shelf transfers without squeezing too hard? Does estimating weight with a small lift add anything beyond slowing down? Can a short reflex catch a shifting load?

## Freeze

Development cases include 20–29. Reserve 10000–10999 for one paired study. The last digit assigns one of ten equally weighted families (100 per family). Draws within families use NumPy default_rng(seed). Sample once per block. Reset the same plant and initial state for each of six controllers. There are **1,000 independent draws, 6,000 runs**. No tuning on test outcomes, best-of rerolls or exclusions for poor grasps. Recover interrupted computation only at the same seed and configuration. Missing blocks must be disclosed. A failed integrity check blocks certification.

The shell measures 104 × 250 × 176 mm. Its starting pose and destination are known. Mass, lateral bias, surface friction, force budget and any moving contents are hidden. Light and heavy change mass. Offset shifts the center of mass. Sliding and soft_fill put 34–62% of mass on a lateral rail with different springs and damping. Slippery reduces friction. Fragile lowers the allowed contact force. Mixed combines low friction, offset and fragility. Dense combines offset and high mass. Combination adds high mass, low friction and a slider. These are stress conditions, equally weighted by design. A slider is a mechanical model of shifting cargo. There is no fluid solver or material fracture.

## Interventions

Every method has the same scheduled reach, palm pads, wrist filtering, balance controller and pressure trim (±6 N around a 29 N target). The robot receives its own pose, joint velocities and wrist forces at 600 Hz. A separate nominal robot model reconstructs dynamics. No camera, language model, ground truth box state, seed, contact IDs or score goes to the controller.

| ID | Added grip request |
|---|---|
| nominal | None |
| strong | Constant +6 N at full squeeze |
| adaptive | Clip 0.35 × (total vertical wrist load in N − 6) to 0–6 N |
| dwell | Adaptive with 30 mm commanded lift, short hold, then slower ascent |
| probe | Same motion as dwell. At 2.78 s replace adaptive increment with a function of estimated mass and load imbalance |
| recover | Probe plus a temporary boost on sustained pressure loss or changed load sharing |

Estimate mass by summing each wrist's median vertical load over [2.55, 2.78) s and dividing by 9.81. The probe increment is 5 × (estimated kg − 2.2) + 4 × absolute normalized wrist imbalance, clipped to [−3, 6] N. The reflex needs six consecutive risky samples between ticks 1680 and 3799. It adds up to 5 N, capped at a total increment of 10 N. It cannot pick up a dropped carton. Check identical payload and feedback traces up to the estimate in the three short-lift variants.

## Outcomes and analysis

All trials last 5,022 steps (8.37 seconds). Direct approaches have extra settling time. Primary outcome **clean** requires the existing warehouse verification (including standing, unassisted carry, opposing contact above 100 mm for ≥300 ticks, no unsupported tick, stable release on shelf), rail excursion below 94 mm and peak 50 ms average summed normal force per hand ≤33 N for fragile/mixed and ≤54 N otherwise. The budgets are illustrative proxies. Report verification without the budget and sensitivity to ±10% limits. Record absolute joint work, wrist mass error including failed lifts, slider travel and tilt. A tilt above 5° followed by a stable release below 3° for the final half second while standing is a descriptive recovery event. A reflex trigger alone earns no credit.

Primary paired contrasts on clean outcome, in order of treatment minus comparison, are adaptive − nominal, adaptive − strong, dwell − adaptive, probe − dwell, recover − probe. Report gains, losses, paired percentage point differences, 95% percentile intervals from 10,000 within-family bootstrap resamples of whole seed pairs (RNG seed 7901), and two-sided exact McNemar tests with Holm correction over five tests at 0.05. Other cuts are exploratory. Inference concerns this simulated mixture, with standing feet, a known table and exact robot state. It does not establish real-world reliability or walking ability.

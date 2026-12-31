# Café release feedback

This local pilot keeps the original heuristic and leaderboard intact. Both arms use the existing heuristic's exact rim measurement, so neither run evaluates camera perception. A Python rule was designed from offline evidence. No external model was called for this pilot, and there was no training.

## Motivation and development

In the existing 100 held heuristic trials, 9 of 16 failed runs had unsupported steps. Their first gaps were at indices 2573–2752 (4.29–4.59 s). Since this informed the rule, those starts are unsuitable as an independent test for it.

Three smoke failures each ended stable with no spills. At 600 Hz the tray first supported the item at steps 2389, 2391 and 2375 for seeds 3, 5 and 7 respectively. Gaps arose well after landing. The wrist sensor registered roughly −25 to −29 N before unloading. At step 2737 on seed 3, hand and tray forces were both zero, between tray loads of 1.66 and 2.40 N. This suggested checking whether reducing downward pressure would allow a gentler release. The wrist reading includes hand dynamics and is only a proxy for tray contact.

The baseline already squeezes in response to slip and wrist force. The candidate adds a one-way adjustment between 3.94 and 4.27 s. At 60 Hz, each newton of compression beyond 3 N relieves 0.12 mm of commanded seating depth, capped at 1.5 mm per update. Depth starts at +11 mm and bottoms out at −6 mm. Latching the adjustment prevents renewed pressure when fingers open. All other behavior is inherited.

The baseline passed 3/6 selected development cases. The candidate passed 5/6. On seeds 3 and 5 unsupported steps fell from two each to zero. On seed 7 they increased from three to five. All three previously passing controls (0, 1, 2) remained successful. This comparison is biased toward failures and only motivated the fresh test.

## Evidence

Run from the project root in a fresh checkout with no discovery outputs. Use one CPU thread per numerical library.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.discovery dev
.venv/bin/python -m scripts.discovery paired
.venv/bin/python -m results.discovery.evidence
.venv/bin/python -m results.discovery.compare
```

The recorder refuses to overwrite trials. The evidence command also requires the original smoke runs. The two analysis commands can be rerun on existing archives.

- `dev.json` and `paired.json` contain the recorder verdicts and evidence hashes. The paired baseline uses the original world runner. The candidate uses its nonvisual trial loop copied into `scripts/discovery.py`. The recorder stores driver and policy hashes and the candidate's 60 Hz `release_trace` (time in seconds, wrist z force in N, seating depth in m).
- `events.csv` records zero-based 600 Hz gap indices and minimum 60 Hz wrist z force over [3.9, 4.5) s. `contact.csv` lists the release interval [3.9, 4.7) s with summed normal loads and the latest recorded wrist force. The latter is sampled after integration at step indices divisible by ten, whereas the policy reads before the step. No interpolation or debouncing enters the verdict.
- `pairs.json` is produced only after identical stress parameters, MuJoCo versions, relevant source hashes and the first 237 recorded samples of joint state, control and sensors have been checked. The two-element arrays put the baseline first.

## Fresh paired test

Both policies passed 8/10 starts (200–209). No verdict changed. Seed 204 went from seven unsupported samples to four, still a failure. On seed 207 both had 22 collision steps. The pilot shows no success-rate advantage. Keep the frozen heuristic. Ten starts cannot establish equivalence.

One Python process ran all twenty fresh trials using the same imported physics module. During seed 208, the on-disk source acquired an optional matched timing branch for vision. The recorder hashes disk at each trial and therefore records different physics hashes for the two runs on that seed. The branch is unused here. Removing only that vision edit in a separate text copy reconstructed the import-time source, verified by its original SHA-256 and archived as `physics_at_import.py.txt`. The comparison checks the observed disk hash transition and equality of the pre-intervention states in every pair.

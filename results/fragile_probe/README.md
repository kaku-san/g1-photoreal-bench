# Separate G1 pilot · the cost of finding out

We tested whether the G1 could flag loose contents without moving them too far. Each sealed carton had a twin with the same shell, mass, pose and initial balance. One had a loose weight and one had strong internal damping. We trained a logistic classifier per motion on 12 pairs of cartons and tested on 24 fresh pairs. Wrist features alone went to the classifier. The motion choices were programmed.

| Requested arc | Correct calls / 48 | Inserts displaced over 10 mm | Both twins correct and all checks passed / 24 |
|---|---:|---:|---:|
| No turn | 29 | 0 | 5 |
| 2 mm | 30 | 0 | 6 |
| 6 mm | 35 | 0 | 11 |
| 14 mm | 48 | 24 | 0 |

The best apparent diagnosis disturbed every loose insert beyond our chosen threshold. At a 20 mm limit, 23 of those pairs passed. The conclusion depends on what disturbance is tolerable. The exercise ends at diagnosis and does not model actual damage. We added synthetic sensor noise to classification, with ideal feedback for the robot. This is a small pilot.

[Protocol](PROTOCOL.md) · [Cases](cases.csv) · [Noise and displacement sensitivity](scores.json) · [Earlier work on tactile estimation](https://era.ed.ac.uk/server/api/core/bitstreams/43e2cd63-fbf5-4d36-8334-8614d1ceae11/content)

After repository setup, run `.venv/bin/python -m scripts.fragile_probe` then `.venv/bin/python -m scripts.fragile_results` to regenerate the cases. All four motion branches use a copy of each twin's initial lift through 2.40 s. Classification uses a 350 ms window ending at 2.80 s.

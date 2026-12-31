# Read a recording

Every folder contains a full simulated attempt. The four cloud records are paired examples chosen to illustrate opposite effects of the same intervention. They are a tiny slice of the study. The other two files are from the separate packing experiment.

| Same start | First trajectory | Second trajectory | What to check |
|---|---|---|---|
| [10512](10512) | [Direct adaptive lift](10512/adaptive/results.json) | [Lift in two stages](10512/dwell/results.json) | Does a gentler start prevent brief support loss? |
| [10521](10521) | [Direct adaptive lift](10521/adaptive/results.json) | [Lift in two stages](10521/dwell/results.json) | Here the intervention changes the result in the opposite direction. |
| [2003](2003) | [Loose](2003/original/results.json) | [Restrained](2003/damped/results.json) | Which recording has unsupported steps even though both land? [Watch both](../../gallery/mystery.mp4) |

From the project root after setup, run the following command to recompute a verdict without changing the published files.

```sh
.venv/bin/python -c 'from core.audit import score; print(score("showcase/mystery/2003/original"))'
```

- `meta.json` records the original seed, body and geometry layout and relevant source digests. In the packing study, read `intervention.json` alongside it. The intervention overrides the nominal rail damping in the seed specification.
- `trajectories.npz` contains physics arrays. Read it with NumPy and `allow_pickle=False`. The watched bodies, rail position in meters and wrist telemetry are logged at 600 Hz. Full visual poses, commands and actuator forces are subsampled at 60 Hz. Wall time records compute speed, so the binary file hash will change on rerun.
- Columns in `telemetry` are left and right filtered vertical load, left and right grip pressure readings expressed as forces, grip adjustment and temporary boost, all in newtons. These are controller-side readings. The score uses the independent contact log.
- `contacts` records tick, two geom IDs, position (three values), normal (three values), normal force and tangential force magnitude. The grip limit uses the maximum over both hands of their rolling 30-tick averages of normal force. `unsupported_steps` counts individual ticks without enough support. Six such ticks can be separated in time.
- `audit.csv` and `results.json` report the same verdict. The JSON includes raw file digests. The displayed film draws contact arrows on sampled frames. Its red timeline markers come from every physics tick. The load diagrams show the recorded hidden rail position for the viewer only.

**Timing note.** The original short-lift scorecards in these folders retain their post-update mass diagnostic. The public trial table calls that value `post_filter_mass_kg`. Its `mass_estimate_kg` uses the exact pre-update samples available when the controller decided. Run the read-only command above to recompute both. The direct and packing tests have no weight-estimation decision.

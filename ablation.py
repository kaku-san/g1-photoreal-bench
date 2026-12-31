"""Match the supervised 11 mm target with fixed pace to isolate the timing choice."""

from record import run
from pathlib import Path

if __name__ == "__main__":
    for seed in (2, 4, 6):
        path = Path(f"runs/clock-fixed{seed}")
        if not (path / "results.json").exists():
            run(
                path,
                seed=seed,
                wait=9,
                realtime=True,
                hz=300,
                cfg={"seat": 0.011, "pace": 1.0},
            )

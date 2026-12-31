"""Publish the small development sweep separately from the frozen stress set."""

from pathlib import Path
from core.leaderboard import check, flatten, write


def main():
    rows = []
    for mode in ("vision", "oracle", "heuristic"):
        group = [
            flatten(check(Path("runs/worldbench/cafe/smoke") / mode / f"{i:03}"))
            for i in range(10)
        ]
        print(mode, sum(row["verified"] for row in group), len(group))
        rows.extend(group)
    write(Path("results/worldbench_development.csv"), rows)


if __name__ == "__main__":
    main()

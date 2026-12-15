# -*- coding: utf-8 -*-
"""Regenerate the S = 5 stream permutation orders from the archived instance ids.

The permutation seeds are the archived milestone seeds (42, 101, 202, 303, 404) and
the procedure is a plain `random.Random(seed).shuffle` over the dataset's instance
list, which is what `data_splits/permutations_S5.csv` reproduces.
"""
import csv
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = [42, 101, 202, 303, 404]


def main():
    ids = defaultdict(list)
    with open(HERE.parent / "data_splits" / "instance_ids.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ids[row["dataset"]].append(row["task_id"])
    out = HERE.parent / "data_splits" / "permutations_S5.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "permutation", "seed", "position", "task_id"])
        for ds in sorted(ids):
            for i, seed in enumerate(SEEDS, start=1):
                order = list(ids[ds])
                random.Random(seed).shuffle(order)
                for pos, tid in enumerate(order, start=1):
                    w.writerow([ds, f"S{i}", seed, pos, tid])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

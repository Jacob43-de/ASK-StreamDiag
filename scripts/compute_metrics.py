# -*- coding: utf-8 -*-
"""Recompute ACC / EM / F1 / MCC from per-instance records, and re-derive every
Wilson interval quoted in the manuscript.

Usage
-----
    python compute_metrics.py --predictions preds.jsonl --gold gold.jsonl
    python compute_metrics.py --verify-intervals

`preds.jsonl` and `gold.jsonl` are aligned on `task_id` and must carry the fields
`task_id`, `dataset`, and `label` (gold) / `prediction` (pred). This schema matches
the per-instance logs; if those logs are not present in your copy of the archive the
first mode exits with a clear message instead of guessing.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stat_utils as su

METRICS = ("ACC", "EM", "F1", "MCC")


def load_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def metrics_for(pred, gold):
    return {
        "ACC": su.accuracy(pred, gold),
        "EM": su.exact_match(pred, gold),
        "F1": su.macro_f1(pred, gold),
        "MCC": su.mcc(pred, gold),
    }


def by_group(preds, golds):
    groups = {}
    gmap = {g["task_id"]: g for g in golds}
    for p in preds:
        g = gmap.get(p["task_id"])
        if g is None:
            continue
        groups.setdefault((g["dataset"], p.get("target_model", "")), ([], []))
        groups[(g["dataset"], p.get("target_model", ""))][0].append(p["prediction"])
        groups[(g["dataset"], p.get("target_model", ""))][1].append(g["label"])
    return groups


def verify_intervals():
    """Every count quoted in the manuscript, recomputed here."""
    checks = [
        ("ablation, full pipeline", 175, 200, (82.2, 91.4)),
        ("ablation, no decomposition", 140, 200, (63.3, 75.9)),
        ("repair, archived run (micro)", 123, 150, (75.1, 87.3)),
        ("repair, disjoint re-execution (micro)", 114, 150, (68.6, 82.1)),
        ("repair, MSU archived (All-Route)", 64, 75, (75.6, 91.6)),
        ("repair, PSK archived (All-Prompt)", 59, 75, (68.1, 86.4)),
    ]
    bad = 0
    print(f"{'quantity':44s} {'k/n':>9s} {'pct':>7s} {'95% Wilson':>15s}  paper")
    for name, k, n, paper in checks:
        kk, nn, pct, lo, hi = su.micro_rate([(k, n)])
        ok = abs(round(lo, 1) - paper[0]) < 0.15 and abs(round(hi, 1) - paper[1]) < 0.15
        bad += 0 if ok else 1
        print(f"{name:44s} {k:4d}/{n:<4d} {pct:6.2f}% {lo:6.1f}--{hi:5.1f}  "
              f"{paper[0]:.1f}--{paper[1]:.1f}  {'ok' if ok else 'MISMATCH'}")
    print("\nall intervals reproduced" if not bad else f"\n{bad} mismatch(es)")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions")
    ap.add_argument("--gold")
    ap.add_argument("--verify-intervals", action="store_true")
    args = ap.parse_args(argv)

    if args.verify_intervals:
        return verify_intervals()
    if not (args.predictions and args.gold):
        ap.error("give --predictions and --gold, or --verify-intervals")

    preds = list(load_jsonl(args.predictions))
    golds = list(load_jsonl(args.gold))
    if not preds:
        print("no prediction records found: per-instance logs are not part of this "
              "snapshot (see logs/README.md); nothing to recompute.", file=sys.stderr)
        return 2

    print(f"{'dataset':12s} {'target':20s} " + " ".join(f"{m:>7s}" for m in METRICS))
    for (ds, model), (p, g) in sorted(by_group(preds, golds).items()):
        row = metrics_for(p, g)
        print(f"{ds:12s} {model:20s} " + " ".join(f"{row[m]:7.4f}" for m in METRICS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

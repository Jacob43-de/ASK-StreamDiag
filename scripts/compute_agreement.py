# -*- coding: utf-8 -*-
"""Judge--human agreement for subtask verdicts.

The manuscript reports 81.33% overall agreement on the 300-task cohort with per-class
precision and recall. Reproducing that number needs both halves of the comparison:

  * `annotations/gold_300.jsonl` -- the human gold labels (shipped);
  * the judge verdicts produced by the Stage-2 judge (the `success`/`reason` JSON
    per subtask). Those verdicts were not committed to the repository, so they are
    not part of this archive.

Usage
-----
    python compute_agreement.py --gold ../annotations/gold_300.jsonl \
        --judge verdicts.jsonl

`verdicts.jsonl` needs one record per subtask:
    {"task_id": "ds_001", "subtask_name": "Algorithm Understanding",
     "judge_label": "Pass"|"Fail"}
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stat_utils as su

TASK = re.compile(r'"task_id"\s*:\s*"([^"]+)"')
DS = re.compile(r'"dataset"\s*:\s*"([^"]+)"')
PAIR = re.compile(r'"subtask_name"\s*:\s*"([^"]+)"'
                 r'[^{]*?"gold_label"\s*:\s*"(Pass|Fail)"')


def load_gold(path):
    """Lenient reader: the archived cohort is not strict JSON on every line."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m_task, m_ds = TASK.search(line), DS.search(line)
            if not (m_task and m_ds):
                continue
            for name, label in PAIR.findall(line):
                out.append({"task_id": m_task.group(1),
                            "dataset": m_ds.group(1),
                            "subtask_name": name,
                            "gold_label": label})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", default=str(Path(__file__).resolve().parent.parent /
                                          "annotations" / "gold_300.jsonl"))
    ap.add_argument("--judge", required=False)
    args = ap.parse_args(argv)

    gold = load_gold(args.gold)
    print(f"gold verdicts: {len(gold)} over {len({g['task_id'] for g in gold})} tasks")

    if not args.judge:
        print("\nno --judge file supplied: the judge verdict logs are not part of this "
              "snapshot, so the 81.33% agreement figure cannot be recomputed here.\n"
              "Pass --judge verdicts.jsonl to compute it.", file=sys.stderr)
        return 2

    judge = {}
    with open(args.judge, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                judge[(r["task_id"], r["subtask_name"])] = r["judge_label"]

    pairs = [(judge[(g["task_id"], g["subtask_name"])], g["gold_label"])
             for g in gold if (g["task_id"], g["subtask_name"]) in judge]
    if not pairs:
        print("no overlapping (task_id, subtask_name) keys between gold and judge files",
              file=sys.stderr)
        return 2

    agree = sum(1 for j, g in pairs if j == g) / len(pairs)
    lo, hi = su.wilson_interval(sum(1 for j, g in pairs if j == g), len(pairs))
    print(f"agreement: {100 * agree:.2f}% ({sum(1 for j, g in pairs if j == g)}/{len(pairs)}; "
          f"95% Wilson {100 * lo:.1f}--{100 * hi:.1f})")

    for lab in ("Pass", "Fail"):
        tp = sum(1 for j, g in pairs if j == lab and g == lab)
        fp = sum(1 for j, g in pairs if j == lab and g != lab)
        fn = sum(1 for j, g in pairs if j != lab and g == lab)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        print(f"{lab}: precision {100 * prec:.2f}%  recall {100 * rec:.2f}%  "
              f"(tp={tp} fp={fp} fn={fn})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

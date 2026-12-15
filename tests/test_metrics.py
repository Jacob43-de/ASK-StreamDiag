# -*- coding: utf-8 -*-
"""Unit tests for the metric and interval helpers.

Runnable with pytest, or standalone:  python tests/test_metrics.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import stat_utils as su


def test_wilson_known_interval():
    lo, hi = su.wilson_interval(123, 150)
    assert round(lo * 100, 1) == 75.1
    assert round(hi * 100, 1) == 87.3


def test_wilson_bounds():
    assert su.wilson_interval(0, 10)[0] == 0.0
    lo, hi = su.wilson_interval(10, 10)
    assert abs(hi - 1.0) < 1e-9 and 0.6 < lo < 0.8


def test_accuracy_and_em():
    assert su.accuracy([1, 0, 1, 1], [1, 1, 1, 0]) == 0.5
    assert su.exact_match(["a b", "c"], ["a  b", "d"]) == 0.5


def test_macro_f1_perfect():
    assert su.macro_f1(["x", "y", "x"], ["x", "y", "x"]) == 1.0


def test_mcc_known_values():
    assert round(su.mcc([1, 0, 1, 0], [1, 0, 1, 0]), 12) == 1.0
    assert round(su.mcc([1, 0, 1, 0], [0, 1, 0, 1]), 12) == -1.0
    assert abs(su.mcc([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-12


def test_micro_rate_matches_paper():
    k, n, pct, lo, hi = su.micro_rate([(175, 200)])
    assert (k, n) == (175, 200)
    assert round(pct, 1) == 87.5
    assert (round(lo, 1), round(hi, 1)) == (82.2, 91.4)
    k, n, pct, lo, hi = su.micro_rate([(64, 75), (59, 75)])
    assert (k, n) == (123, 150) and round(pct, 2) == 82.0


def test_permutations_are_valid_permutations():
    import csv
    from collections import defaultdict
    path = Path(__file__).resolve().parent.parent / "data_splits" / "permutations_S5.csv"
    groups = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[(row["dataset"], row["permutation"])].append(row["task_id"])
    for key, ids in groups.items():
        assert len(ids) == len(set(ids)), f"duplicate id in {key}"
    for ds in {k[0] for k in groups}:
        lengths = {len(v) for k, v in groups.items() if k[0] == ds}
        assert len(lengths) == 1, f"unbalanced permutations for {ds}"


def test_gold_cohort_sizes():
    import json
    path = Path(__file__).resolve().parent.parent / "annotations" / "gold_300.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    assert len(rows) == 300
    verdicts = sum(len(r["subtask_annotations"]) for r in rows)
    assert verdicts == 1296, f"expected 1296 subtask verdicts, found {verdicts}"
    ds = [r["dataset"] for r in rows]
    assert ds.count("DS-1000") == 100 and ds.count("DDXPlus") == 100 and ds.count("ToolBench") == 100
    labels = {s["gold_label"] for r in rows for s in r["subtask_annotations"]}
    assert labels <= {"Pass", "Fail"}, f"unexpected labels {labels}"
    trunc = [r for r in rows if r.get("_note")]
    assert len(trunc) == 1 and trunc[0]["task_id"] == "tool_022"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {fn.__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)

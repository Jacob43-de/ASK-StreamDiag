# -*- coding: utf-8 -*-
"""Small statistics helpers shared by the analysis scripts.

Implemented with the standard library only, so that every reported interval can be
recomputed without installing anything.
"""
import math
from typing import Iterable, Sequence

Z_95 = 1.959963984540054


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple:
    """95% Wilson score interval for k successes out of n trials."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = max(0.0, centre - half)
    hi = min(1.0, centre + half)
    return lo, hi


def accuracy(pred: Sequence, gold: Sequence) -> float:
    _check(pred, gold)
    if not gold:
        return float("nan")
    return sum(int(p == g) for p, g in zip(pred, gold)) / len(gold)


def exact_match(pred: Sequence, gold: Sequence) -> float:
    """Whitespace-normalised string equality (the EM used in the paper)."""
    _check(pred, gold)
    if not gold:
        return float("nan")
    norm = lambda s: " ".join(str(s).split()).strip()
    return sum(int(norm(p) == norm(g)) for p, g in zip(pred, gold)) / len(gold)


def macro_f1(pred: Sequence, gold: Sequence) -> float:
    """Macro-averaged F1 over the labels that occur in gold or pred."""
    _check(pred, gold)
    labels = sorted(set(map(str, gold)) | set(map(str, pred)))
    scores = []
    for lab in labels:
        tp = sum(1 for p, g in zip(pred, gold) if str(p) == lab and str(g) == lab)
        fp = sum(1 for p, g in zip(pred, gold) if str(p) == lab and str(g) != lab)
        fn = sum(1 for p, g in zip(pred, gold) if str(p) != lab and str(g) == lab)
        denom = 2 * tp + fp + fn
        if denom:
            scores.append(2 * tp / denom)
    return sum(scores) / len(scores) if scores else float("nan")


def mcc(pred: Sequence, gold: Sequence) -> float:
    """Multiclass Matthews correlation coefficient (no sklearn dependency)."""
    _check(pred, gold)
    labels = sorted(set(map(str, gold)) | set(map(str, pred)))
    idx = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    if k < 2:
        return float("nan")
    conf = [[0] * k for _ in range(k)]
    for p, g in zip(pred, gold):
        conf[idx[str(g)]][idx[str(p)]] += 1
    t = sum(sum(row) for row in conf)
    row_sum = [sum(conf[i]) for i in range(k)]
    col_sum = [sum(conf[i][j] for i in range(k)) for j in range(k)]
    correct = sum(conf[i][i] for i in range(k))
    num = correct * t - sum(c * r for c, r in zip(col_sum, row_sum))
    den = math.sqrt((t * t - sum(c * c for c in col_sum)) *
                    (t * t - sum(r * r for r in row_sum)))
    return num / den if den else float("nan")


def micro_rate(pairs: Iterable) -> tuple:
    """Micro-average over groups given as (successes, trials) count pairs.

    Returns (k, n, pct, lo, hi) with the Wilson interval in percent.
    """
    k = n = 0
    for succ, cnt in pairs:
        k += int(succ)
        n += int(cnt)
    if n <= 0:
        raise ValueError("micro_rate needs a positive total")
    lo, hi = wilson_interval(k, n)
    return k, n, 100.0 * k / n, 100.0 * lo, 100.0 * hi


def _check(a, b):
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} pred vs {len(b)} gold")

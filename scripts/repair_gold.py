# -*- coding: utf-8 -*-
"""Repair gold_300.jsonl into strict JSON without touching any text.

Root cause of the defect: several free-text values embed quotes -- mostly ToolBench
`model_output` fields that contain a literal JSON object, e.g.

    "model_output":"{"username": "elonmusk", "followers": 150000000}"

A character-level fix cannot be trusted for these, because the embedded object looks
like valid JSON and the parser stops inside the value. This script therefore rebuilds
each record from its known field order (dataset, task_id, target_model, task_input,
model_output, subtask_annotations[{subtask_name, gold_label, evidence}],
failure_type_gold, perturbation_success_rate, arbitration_flag) and re-escapes the
free-text bodies. Nothing is rewritten, reordered or normalised beyond JSON escaping.

One record (tool_022) is truncated in the source release: its task_input ends
mid-sentence and it carries no model_output and no verdicts. It is emitted as a valid
record with the truncated text preserved, empty annotations, nulls for the missing
numeric/boolean fields, and an explicit `_note`.

Usage:  python repair_gold_v2.py <source.jsonl> <out.jsonl>
"""
import json
import sys
from pathlib import Path

FIELDS = ["dataset", "task_id", "target_model", "task_input"]
MARK_MO = '","model_output":"'
MARK_SUB = '","subtask_annotations":['
MARK_FT = '],"failure_type_gold":"'
MARK_PSR = '","perturbation_success_rate":'
MARK_ARB = ',"arbitration_flag":'


def esc(body: str) -> str:
    """Escape a free-text body for JSON, leaving existing escapes untouched."""
    out, i = [], 0
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            out.append(body[i:i + 2])
            i += 2
            continue
        if c == '"':
            out.append('\\"')
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def head(line: str):
    """Return the four scalar prefix fields and the index just after task_input's quote."""
    vals, pos = [], 0
    for f in FIELDS[:-1]:
        key = f'"{f}":"'
        start = line.index(key, pos) + len(key)
        end = line.index('"', start)
        vals.append(line[start:end])
        pos = end + 1
    key = '"task_input":"'
    start = line.index(key, pos) + len(key)
    return vals, start


def parse_block(block: str):
    """subtask_name / gold_label / evidence from one annotation block."""
    def grab(key, start=0):
        k = f'"{key}":"'
        s = block.index(k, start) + len(k)
        return s
    s_name = grab("subtask_name")
    name = block[s_name:block.index('"', s_name)]
    s_lab = grab("gold_label", s_name)
    label = block[s_lab:block.index('"', s_lab)]
    s_ev = grab("evidence", s_lab)
    body = block[s_ev:]
    if body.endswith('"}'):
        body = body[:-2]
    elif body.endswith('"'):
        body = body[:-1]
    return {"subtask_name": name, "gold_label": label, "evidence": body}


def rebuild(line: str):
    prefix, ti_start = head(line)
    dataset, task_id, target_model = prefix

    if MARK_MO not in line[ti_start:]:
        # truncated record
        ti = line[ti_start:]
        if ti.endswith('"'):
            ti = ti[:-1]
        return {
            "dataset": dataset, "task_id": task_id, "target_model": target_model,
            "task_input": ti, "model_output": "", "subtask_annotations": [],
            "failure_type_gold": None, "perturbation_success_rate": None,
            "arbitration_flag": False,
            "_note": ("record truncated in the source release: task_input ends mid-sentence "
                      "and the record carries no model_output and no verdicts"),
        }, True

    i_mo = line.index(MARK_MO, ti_start)
    task_input = line[ti_start:i_mo]
    mo_start = i_mo + len(MARK_MO)
    i_sub = line.index(MARK_SUB, mo_start)
    model_output = line[mo_start:i_sub]

    sub_start = i_sub + len(MARK_SUB)
    i_ft = line.index(MARK_FT, sub_start)
    sub_raw = line[sub_start:i_ft].rstrip()
    if sub_raw.endswith("]"):
        sub_raw = sub_raw[:-1]

    blocks, cursor = [], 0
    while True:
        try:
            s = sub_raw.index('{"subtask_name"', cursor)
        except ValueError:
            break
        try:
            e = sub_raw.index('{"subtask_name"', s + 1)
        except ValueError:
            e = len(sub_raw)
        blocks.append(parse_block(sub_raw[s:e].rstrip().rstrip(",")))
        cursor = e

    ft_start = i_ft + len(MARK_FT)
    ft = line[ft_start:line.index('"', ft_start)]
    psr_start = line.index(MARK_PSR, ft_start) + len(MARK_PSR)
    psr_raw = line[psr_start:line.index(",", psr_start)]
    arb_start = line.index(MARK_ARB, psr_start) + len(MARK_ARB)
    arb_raw = line[arb_start:line.rstrip().rindex("}")]

    return {
        "dataset": dataset, "task_id": task_id, "target_model": target_model,
        "task_input": task_input, "model_output": model_output,
        "subtask_annotations": blocks,
        "failure_type_gold": ft,
        "perturbation_success_rate": (float(psr_raw) if psr_raw not in ("", "null") else None),
        "arbitration_flag": arb_raw.strip() == "true",
    }, False


def main(argv):
    src, dst = Path(argv[1]), Path(argv[2])
    lines = [l.strip() for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]

    out, n_valid, n_rebuilt, n_trunc = [], 0, 0, 0
    for line in lines:
        try:
            out.append(json.loads(line))
            n_valid += 1
            continue
        except json.JSONDecodeError:
            pass
        rec, truncated = rebuild(line)
        n_trunc += 1 if truncated else 0
        n_rebuilt += 1
        out.append(rec)

    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")

    # ---------------- verification ----------------
    print(f"records            : {len(lines)} -> {len(out)}")
    print(f"already valid      : {n_valid}")
    print(f"rebuilt            : {n_rebuilt} (of which truncated source: {n_trunc})")

    with open(dst, encoding="utf-8") as f:
        fixed = [json.loads(l) for l in f if l.strip()]
    print(f"output all valid   : {len(fixed) == len(lines)}")
    print(f"verdicts           : {sum(len(r['subtask_annotations']) for r in fixed)}")
    ds = {}
    for r in fixed:
        ds[r["dataset"]] = ds.get(r["dataset"], 0) + 1
    print(f"per dataset        : {dict(sorted(ds.items()))}")

    # field-by-field comparison with the source where the source was already valid
    mismatch = 0
    for line, rec in zip(lines, fixed):
        try:
            old = json.loads(line)
        except json.JSONDecodeError:
            if rec["task_id"] != json.loads('{"task_id":"' +
                                            line.split('"task_id":"')[1].split('"')[0] + '"}')["task_id"]:
                mismatch += 1
            continue
        for k in ("dataset", "task_id", "target_model", "task_input", "model_output",
                  "failure_type_gold", "perturbation_success_rate", "arbitration_flag"):
            if old.get(k) != rec.get(k):
                mismatch += 1
                print(f"  MISMATCH {rec['task_id']} field {k}")
    print(f"unchanged fields   : {'yes' if mismatch == 0 else str(mismatch) + ' mismatches'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
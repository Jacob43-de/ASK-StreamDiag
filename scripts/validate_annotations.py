# -*- coding: utf-8 -*-
"""Check the archived gold cohort and, optionally, emit a normalised copy.

The shipped `annotations/gold_300.jsonl` is not strict JSON on every line: the
`model_output` text carries unescaped double quotes. This script reports the status
line by line and can write a best-effort `jsonl` in which the free-text quotes are
escaped, so that downstream tooling can consume the records.

Usage
-----
    python validate_annotations.py                        # report only
    python validate_annotations.py --lenient out.jsonl    # write normalised copy
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "annotations" / "gold_300.jsonl"

HEAD = {
    "dataset": re.compile(r'"dataset"\s*:\s*"([^"]+)"'),
    "task_id": re.compile(r'"task_id"\s*:\s*"([^"]+)"'),
    "target_model": re.compile(r'"target_model"\s*:\s*"([^"]+)"'),
    "failure_type_gold": re.compile(r'"failure_type_gold"\s*:\s*"([^"]*)"'),
    "perturbation_success_rate": re.compile(r'"perturbation_success_rate"\s*:\s*([0-9.]+)'),
}
LABEL = re.compile(r'"gold_label"\s*:\s*"(Pass|Fail)"')
NAME = re.compile(r'"subtask_name"\s*:\s*"([^"]+)"')


def repair(line: str) -> str:
    """Escape quotes that appear inside the free-text values of a record."""
    out, i, in_value = [], 0, False
    while i < len(line):
        ch = line[i]
        if not in_value:
            out.append(ch)
            if ch == ":":
                # start of a value; skip whitespace and check for a string
                j = i + 1
                while j < len(line) and line[j] == " ":
                    out.append(line[j])
                    j += 1
                if j < len(line) and line[j] == '"':
                    out.append('"')
                    in_value = True
                    i = j + 1
                    continue
            i += 1
            continue
        # inside a string value: a quote is a terminator only if the next
        # non-space character is one of , } ]
        if ch == "\\":
            out.append(line[i:i + 2])
            i += 2
            continue
        if ch == '"':
            j = i + 1
            while j < len(line) and line[j] == " ":
                j += 1
            if j >= len(line) or line[j] in ",}]":
                out.append('"')
                in_value = False
                i += 1
                continue
            out.append('\\"')
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", nargs="?", default=str(DEFAULT))
    ap.add_argument("--lenient", metavar="OUT", help="write a normalised copy here")
    args = ap.parse_args(argv)

    lines = [l.strip() for l in open(args.path, encoding="utf-8") if l.strip()]
    ok = bad = 0
    verdicts = 0
    ds = Counter()
    out_lines = []
    for lineno, line in enumerate(lines, 1):
        try:
            rec = json.loads(line)
            ok += 1
        except json.JSONDecodeError as exc:
            bad += 1
            rec = None
            if lineno <= 10:
                print(f"line {lineno}: {exc}", file=sys.stderr)
            if args.lenient:
                try:
                    rec = json.loads(repair(line))
                except json.JSONDecodeError:
                    rec = None
        if rec is not None and args.lenient:
            out_lines.append(json.dumps(rec, ensure_ascii=False))
        for rx in (HEAD["dataset"],):
            m = rx.search(line)
            if m:
                ds[m.group(1)] += 1
        verdicts += len(LABEL.findall(line))

    print(f"records          : {len(lines)}")
    print(f"strict JSON ok   : {ok}")
    print(f"strict JSON bad  : {bad}")
    print(f"subtask verdicts : {verdicts}")
    print(f"per dataset      : {dict(sorted(ds.items()))}")
    if args.lenient:
        with open(args.lenient, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(out_lines) + "\n")
        print(f"wrote {len(out_lines)} normalised records to {args.lenient}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

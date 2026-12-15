# Annotation repair, from the repository file to this archive

## What was wrong

The repository shipped `human_annotated_gold_300.jsonl` with
71 of 300 lines that no JSON parser accepts. Two distinct defects:

1. **Unescaped quotes in free text** (70 records). Mostly ToolBench
   `model_output` fields that contain a literal JSON object, so the quote that should
   close the string value sits inside the value:

   ```
   "model_output":"{"username": "elonmusk", "followers": 150000000}"
   ```

   A character-level "escape the next quote" fix cannot work here, because the
   embedded object is itself balanced: the parser stops at the end of the object and
   then reports *extra data*.

2. **One truncated record** (`tool_022`): `task_input` ends mid-sentence
   ("... for username 'john_doe' using") and the record carries no `model_output`,
   no annotations and no failure type.

## How it was repaired

`../scripts/repair_gold.py` rebuilds a record from its documented field order --
`dataset`, `task_id`, `target_model`, `task_input`, `model_output`,
`subtask_annotations` (items of `subtask_name`, `gold_label`, `evidence`),
`failure_type_gold`, `perturbation_success_rate`, `arbitration_flag` -- and then
JSON-escapes the free-text bodies, leaving existing escape sequences untouched.

Nothing else is changed: no field is renamed, dropped or added (except the explicit
`"_note"` on the truncated record), no text is rewritten, no ordering is touched.

## How it was verified

| check | result |
|---|---|
| records | 300 -> 300 |
| strict-JSON parseable | 229 -> 300 |
| subtask verdicts | 1296 -> 1296 |
| tasks per dataset | DS-1000 100 / DDXPlus 100 / ToolBench 100 (unchanged) |
| `(subtask_name, gold_label)` sequence per task | identical to source |
| `failure_type_gold`, `perturbation_success_rate` per task | identical to source |
| values of the 229 already-valid records | identical after re-serialisation |

The comparison is done twice: once inside `repair_gold.py` at repair time, and again by
`validate_annotations.py` and `tests/test_metrics.py` on the shipped file.

## Consequence for readers

Anything that required strict parsing -- `pandas.read_json`, `jsonlines`, a naive
`[json.loads(l) for l in open(...)]` -- previously failed on this cohort. It now works:

```python
import json
rows = [json.loads(l) for l in open("annotations/gold_300.jsonl", encoding="utf-8")]
print(len(rows), sum(len(r["subtask_annotations"]) for r in rows))   # 300 1296
```

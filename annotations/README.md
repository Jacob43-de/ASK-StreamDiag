# annotations/

`gold_300.jsonl` is the de-identified human gold cohort: 300 tasks
({'DDXPlus': 100, 'DS-1000': 100, 'ToolBench': 100}), 1296 subtask verdicts, one record per task.
All 300 records are valid JSON.

Per record: `dataset`, `task_id`, `target_model`, `task_input`, `model_output`,
`subtask_annotations` (per-subtask `gold_label` plus the annotator's `evidence`),
`failure_type_gold`, `perturbation_success_rate`, `arbitration_flag`.

No annotator identity, no free-text personal data and no patient record is present;
the DDXPlus vignettes are synthetic.

## Repair relative to the original repository file

The file that sat in the repository was invalid JSON on
71 of 300 lines (unescaped quotes inside
`model_output`). It has been repaired here: 71 records rebuilt, all
300 now parse, with subtask labels, failure types and success rates verified
unchanged. One source record (`tool_022`) is truncated in the original data — it is
kept as a valid record with empty annotations and an explicit `"_note"` rather than
invented content. Audit trail: `REPAIR.md`, `validation_report.txt`,
`../scripts/repair_gold.py`.

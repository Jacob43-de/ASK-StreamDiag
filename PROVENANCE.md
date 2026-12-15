# Provenance of every directory

This file exists so that a reader can tell an original run artifact from a
protocol reconstruction. Nothing here is silently upgraded.

| path | kind | source |
|---|---|---|
| `prompts/target_prompts.md`, `dispatcher.md`, `judge_prompt.md`, `subtask_taxonomy.md` | original | exported byte-for-byte from `common/prompts.py` |
| `prompts/judge_rubric_M1_M4.md`, `diagnostic_set_P5.md` | protocol reconstruction | written from the method text of the manuscript; the rubric prose is documentation, the verbatim helper prompts inside are copied from `common/prompts.py` |
| `configs/hyperparameters.yaml` | original values | manuscript Table "Hyperparameter settings", plus the seeds quoted in the repair section |
| `configs/models.csv` | partial | model roles from the code and the result tables; snapshot identifiers were never logged (column left empty) |
| `data_splits/instance_ids.csv` | original | task ids of the annotation cohort, extracted from `annotations/gold_300.jsonl` |
| `data_splits/permutations_S5.csv` | protocol reconstruction | `scripts/make_splits.py` with the archived seeds 42/101/202/303/404 over the archived ids. The original run orders were not persisted, so these reproduce the procedure, not the historical sequence |
| `annotations/gold_300.jsonl` | original data, repaired serialisation | rebuilt from `human_annotated_gold_300.jsonl`; 71 of 300 records were invalid JSON as shipped and are now strict JSON, with subtask labels, failure types and success rates verified unchanged. Audit trail: `annotations/REPAIR.md` |
| `annotations/validation_report.txt`, `annotations/README.md`, `annotations/REPAIR.md` | new tooling output | produced by `scripts/validate_annotations.py` / `scripts/repair_gold.py` |
| `scripts/repair_gold.py` | new tooling | the exact repair procedure, re-runnable on the original file |
| `logs/*.csv.gz`, `*.txt.gz`, `*.xlsx` | original | result files of the release, gzip-compressed, contents unchanged |
| `scripts/baselines/`, `scripts/analysis/`, `scripts/plot/`, `scripts/gemini25_flash_rerun/`, `scripts/run_ask_streamdiag.py`, `scripts/matched_budget_eval.py`, `scripts/run_budget_controls.py` | original code | release scripts; file names normalised to English (old-to-new mapping in `MANIFEST.csv`) |
| `scripts/stat_utils.py`, `compute_metrics.py`, `compute_agreement.py`, `make_splits.py`, `reproduce_all_tables_and_figs.py` | new tooling | written for this archive to make the reported counts auditable; no experimental result depends on them |
| `tests/test_metrics.py` | new tooling | unit tests for the above |
| `tests/test_dry_run.py` | original | `gemini25_flash_rerun_code/test_dry_run.py` |
| `figures/*.pdf`, `*.png` | original | figure exports of the release, renamed to manuscript order |
| `figures/src/` | gap | Draw.io sources were never committed; see `figures/src/README.md` |
| `common/` | original | shared package of the release |
| `README_original.md` | original | the repository README of the release |

## Verification performed when assembling this archive

* `python tests/test_metrics.py` -- metric helpers, permutation validity and cohort size.
* `python scripts/compute_metrics.py --verify-intervals` -- every Wilson interval
  quoted in the manuscript, recomputed from its integer counts.
* `python scripts/validate_annotations.py` -- 300 records, all strict JSON, 1296
  verdicts.
* `python scripts/repair_gold.py <source> <out>` -- the repair procedure; its built-in
  check confirms the label sequences and scalar fields are unchanged.
* `python scripts/compute_agreement.py` -- reports the gold side only; the judge
  verdicts it would need are not archived.
* cohort arithmetic: 300 tasks, 1296 subtask verdicts (the number quoted in the
  abstract), 100 tasks per dataset, failure types MSU 101 / PSK 101 / Reliable 97.

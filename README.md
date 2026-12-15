# ASK-StreamDiag v2.0.0 -- archived release

Frozen, citable release of the code, prompts, diagnostic records and result tables of
*ASK-StreamDiag: atomic subtask failure diagnosis and prompt perturbation boundary
analysis for streaming LLM evaluation*.

* DOI: **10.5281/zenodo.25242151**
* Mirror: <https://github.com/Jacob43-de/ASK-StreamDiag/releases/tag/v2.0.0>
* Licence: MIT

## Layout

```
prompts/       verbatim prompt templates, dispatcher, judge rubric (M1--M4), P_diag, P_repair
configs/       frozen hyperparameters, model roles
data_splits/   instance identifiers and the S = 5 stream permutation orders
annotations/   de-identified human gold labels, 300 tasks / 1296 subtask verdicts
logs/          aggregated run results (gzip) exactly as produced by the archived runs
scripts/       pipeline, baselines, analyses, plotting, metric and agreement tools
tests/         unit tests for the metric helpers and the dry-run harness
figures/       vector PDFs of Figures 1--8 (editable sources: figures/src/)
common/        shared package (clients, data loader, prompts, scorer)
docs/          case-study write-up
```

## Quick start

```bash
python -m pip install -r requirements.txt
python tests/test_metrics.py                 # metric + interval unit tests
python scripts/compute_metrics.py --verify-intervals
python scripts/reproduce_all_tables_and_figs.py
```

`compute_metrics.py --verify-intervals` re-derives every Wilson interval quoted in the
manuscript from the integer counts; `reproduce_all_tables_and_figs.py` chains the
steps the archive supports and says out loud which steps it cannot run.

## What the archive contains, and what it does not

Included: prompts verbatim from the release, the subtask taxonomy, the M1--M4 rubric,
`P_diag` (D1--D5) and `P_repair` (R-CODE / R-TOOL / R-MED), instance identifiers, the
`S = 5` permutations, the 300-task / 1296-verdict gold cohort, the aggregated
result tables, all runnable code, the metric tools and the figure PDFs.

Not included, and stated as gaps rather than glossed over: per-instance prediction
logs, judge verdict logs, perturbation traces, per-call telemetry, dated model
snapshot identifiers, per-model unit prices, the Draw.io sources of Figures 1--2, and
the DS-1000 / StableToolBench / held-out-repair drivers. See `PROVENANCE.md` and
`logs/README.md` for the consequence of each gap.

The annotation cohort was invalid JSON on 71 of its 300 records as it sat in the
repository; it is shipped here in repaired form (all 300 records parse, labels
unchanged) and the repair is fully auditable in `annotations/REPAIR.md`.

## Data

DS-1000, DDXPlus and ToolBench are used from their original public sources; this
archive does not redistribute them. The annotation cohort in `annotations/` is
de-identified: it carries no annotator identity, no free-text personal data and no
patient records (the DDXPlus vignettes are synthetic).

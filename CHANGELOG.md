# Changelog

## v2.0.1 -- 2026-12-16

* nnotations/gold_300.jsonl repaired: 71 of 300 records that were invalid JSON
  (unescaped quotes inside free text; one record truncated in the source) rebuilt by
  scripts/repair_gold.py as strict JSON; subtask labels, failure types and
  perturbation success rates verified unchanged against the previous file. Audit
  trail in nnotations/REPAIR.md and nnotations/validation_report.txt.
* Repository tree organised into prompts/, configs/, data_splits/,
  nnotations/, logs/, scripts/, 	ests/, igures/, common/, docs/,
  matching the Code availability section of the manuscript; original file names are
  mapped in MANIFEST.csv.
* Documentation only (2026-12-18): README.md, CITATION.cff, MANIFEST.csv and
  this file now cite this GitHub repository and its release pages as the location of
  the release; the DOI field and the repository-archive metadata file were removed.
  No code, data, annotation or result file changed.

## v2.0.0 -- 2026-12-15

Initial release of the code, prompts, diagnostic records and aggregated result tables,
in the repository layout listed above.

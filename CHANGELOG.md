# Changelog

## v2.0.0 -- 2026-12-15

Initial frozen release.

Repository-tree revision of the same day (`v2.0.0` tag, this tree):

* `annotations/gold_300.jsonl` replaced by a strict-JSON version: 71 of 300 records
  rebuilt by `scripts/repair_gold.py`; subtask labels, failure types and success
  rates verified unchanged against the previous file. Audit trail in
  `annotations/REPAIR.md`.
* Added `annotations/REPAIR.md`, `annotations/validation_report.txt`,
  `scripts/repair_gold.py`, `scripts/validate_annotations.py`, `CHANGELOG.md`.
* Repository layout organised into `prompts/`, `configs/`, `data_splits/`,
  `annotations/`, `logs/`, `scripts/`, `tests/`, `figures/`, `common/`, `docs/`;
  original file names are mapped in `MANIFEST.csv`.

The Zenodo record 10.5281/zenodo.25242151 (v2.0.0) was published before this repair and
still carries the pre-repair annotation file; this tree supersedes it.
